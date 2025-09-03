#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分布式训练脚本 - 基于QGPO的Soter优化训练（多GPU支持）
Distributed Training Script - QGPO-based Soter optimization training with Multi-GPU support

使用方法:
    # 单机多卡训练（8张A100）
    python -m torch.distributed.launch --nproc_per_node=8 train_distributed.py --config config.py --mode train
    
    # 或者使用torchrun（推荐）
    torchrun --nproc_per_node=8 train_distributed.py --config config.py --mode train
"""

import os
import sys
import argparse
import json
import datetime
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import numpy as np
from typing import Dict, Any, Optional
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 添加项目路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

# 导入项目模块
from config import (
    get_base_config, get_environment_config, get_qgpo_config,
    get_dataset_config, get_evaluation_config
)
from algorithms.qgpo_algorithm import QGPOAlgorithm
from utils import Logger, MetricsTracker, CheckpointManager


def setup_distributed(rank, world_size, backend='nccl'):
    """
    初始化分布式训练环境
    
    Args:
        rank: 当前进程的rank
        world_size: 总进程数
        backend: 分布式后端
    """
    print(f"Rank {rank}: Setting up distributed environment...")
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'  # 使用PyTorch默认端口
    
    print(f"Rank {rank}: Initializing process group with backend {backend}...")
    # 初始化进程组，添加超时
    dist.init_process_group(
        backend, 
        rank=rank, 
        world_size=world_size,
        timeout=timedelta(seconds=300)  # 5分钟超时
    )
    
    print(f"Rank {rank}: Setting CUDA device...")
    # 设置当前设备
    torch.cuda.set_device(rank)
    
    print(f"Rank {rank}/{world_size} process initialized successfully")


def cleanup_distributed():
    """
    清理分布式训练环境
    """
    dist.destroy_process_group()


def setup_logging(rank, log_level: str = 'INFO'):
    """
    设置分布式日志配置
    
    Args:
        rank: 当前进程rank
        log_level: 日志级别
    """
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f'Invalid log level: {log_level}')
    
    # 只在主进程输出详细日志
    if rank == 0:
        logging.basicConfig(
            level=numeric_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
    else:
        logging.basicConfig(level=logging.WARNING)


def set_random_seeds(seed: int, rank: int):
    """
    设置随机种子以确保可重现性
    
    Args:
        seed: 基础随机种子
        rank: 当前进程rank
    """
    # 为每个进程设置不同的种子
    process_seed = seed + rank
    torch.manual_seed(process_seed)
    torch.cuda.manual_seed(process_seed)
    torch.cuda.manual_seed_all(process_seed)
    np.random.seed(process_seed)
    
    # 设置确定性算法（可能影响性能）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_experiment_directory(base_dir: str, experiment_name: Optional[str] = None, rank: int = 0) -> str:
    """
    创建实验目录（只在主进程执行）
    
    Args:
        base_dir: 基础目录
        experiment_name: 实验名称
        rank: 当前进程rank
        
    Returns:
        str: 实验目录路径
    """
    if experiment_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        experiment_name = f'qgpo_soter_distributed_{timestamp}'
        
    experiment_dir = os.path.join(base_dir, experiment_name)
    
    # 只在主进程创建目录
    if rank == 0:
        os.makedirs(experiment_dir, exist_ok=True)
        
        # 创建子目录
        subdirs = ['logs', 'checkpoints', 'results', 'plots']
        for subdir in subdirs:
            os.makedirs(os.path.join(experiment_dir, subdir), exist_ok=True)
    
    # 等待主进程创建完目录
    if dist.is_initialized():
        dist.barrier()
        
    return experiment_dir


def save_config(config: Dict[str, Any], save_path: str, rank: int = 0):
    """
    保存配置文件（只在主进程执行）
    
    Args:
        config: 配置字典
        save_path: 保存路径
        rank: 当前进程rank
    """
    if rank == 0:
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False, default=str)


def load_config_from_file(config_file: str) -> Dict[str, Any]:
    """
    从文件加载配置
    
    Args:
        config_file: 配置文件路径
        
    Returns:
        Dict: 配置字典
    """
    if config_file.endswith('.py'):
        # 从Python模块加载配置
        import importlib.util
        spec = importlib.util.spec_from_file_location("config", config_file)
        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)
        
        # 合并所有配置为嵌套结构
        from easydict import EasyDict
        config = EasyDict({
            'base': config_module.get_base_config(),
            'env': config_module.get_environment_config(),
            'qgpo': config_module.get_qgpo_config(),
            'dataset': config_module.get_dataset_config(),
            'eval': config_module.get_evaluation_config()
        })
        
        return config
        
    elif config_file.endswith('.json'):
        # 从JSON文件加载配置
        with open(config_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    else:
        raise ValueError(f"Unsupported config file format: {config_file}")


class DistributedQGPOAlgorithm(QGPOAlgorithm):
    """
    分布式QGPO算法类
    """
    
    def __init__(self, config, rank, world_size, experiment_dir=None):
        self.rank = rank
        self.world_size = world_size
        self.is_main_process = (rank == 0)
        self.experiment_dir = experiment_dir
        
        # 调用父类初始化
        super().__init__(config)
        
        # 包装模型为DDP
        self._wrap_models_with_ddp()
        
        # 设置分布式数据加载器
        self._setup_distributed_dataloaders()
        
    def _wrap_models_with_ddp(self):
        """
        将模型包装为DistributedDataParallel
        """
        # 包装扩散策略网络
        self.policy = DDP(
            self.policy,
            device_ids=[self.rank],
            output_device=self.rank,
            find_unused_parameters=True
        )
        
        # 包装Q网络
        self.critic.q_network = DDP(
            self.critic.q_network,
            device_ids=[self.rank],
            output_device=self.rank,
            find_unused_parameters=True
        )
        
        # 如果有目标网络，也需要包装
        if hasattr(self.critic, 'target_q_network') and self.critic.target_q_network is not None:
            self.critic.target_q_network = DDP(
                self.critic.target_q_network,
                device_ids=[self.rank],
                output_device=self.rank,
                find_unused_parameters=True
            )
    
    def _setup_distributed_dataloaders(self):
        """
        设置分布式数据加载器
        """
        # 创建分布式采样器
        train_sampler = DistributedSampler(
            self.dataset_manager.train_dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=True
        )
        
        val_sampler = DistributedSampler(
            self.dataset_manager.val_dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=False
        )
        
        # 重新创建数据加载器
        self.train_loader = torch.utils.data.DataLoader(
            self.dataset_manager.train_dataset,
            batch_size=self.config.qgpo.training.batch_size // self.world_size,  # 每个GPU的batch size
            sampler=train_sampler,
            num_workers=self.config.qgpo.training.num_workers,
            pin_memory=True,
            drop_last=True
        )
        
        self.val_loader = torch.utils.data.DataLoader(
            self.dataset_manager.val_dataset,
            batch_size=self.config.qgpo.training.batch_size // self.world_size,
            sampler=val_sampler,
            num_workers=self.config.qgpo.training.num_workers,
            pin_memory=True,
            drop_last=False
        )
        
        self.train_sampler = train_sampler
        self.val_sampler = val_sampler
    
    def train(self, num_epochs: Optional[int] = None, start_epoch: int = 0):
        """
        分布式训练主循环
        
        Args:
            num_epochs: 训练轮数
            start_epoch: 开始轮数
        """
        if self.is_main_process:
            logger = logging.getLogger('DistributedTraining')
            logger.info(f"Starting distributed QGPO training on {self.world_size} GPUs...")
        
        if num_epochs is None:
            num_epochs = self.config.qgpo.training.max_epochs
        
        self.current_epoch = start_epoch
        
        for epoch in range(start_epoch, num_epochs):
            self.current_epoch = epoch
            
            # 设置epoch以确保数据打乱的随机性
            self.train_sampler.set_epoch(epoch)
            
            # 训练一个epoch
            train_metrics = self._train_epoch()
            
            # 验证（只在主进程进行详细验证）
            if epoch % self.config.qgpo.training.val_interval == 0:
                val_metrics = self._validate()
                
                # 只在主进程记录和保存
                if self.is_main_process:
                    self._log_metrics(epoch, train_metrics, val_metrics)
                    
                    # 保存检查点
                    if val_metrics['performance'] > self.best_performance:
                        self.best_performance = val_metrics['performance']
                        self._save_checkpoint(epoch, is_best=True)
                        
            # 定期保存（只在主进程）
            if self.is_main_process and epoch % self.config.qgpo.training.save_interval == 0:
                self._save_checkpoint(epoch, is_best=False)
                
            # 同步所有进程
            dist.barrier()
                
            # 更新学习率
            if self.policy_scheduler is not None:
                self.policy_scheduler.step()
            if self.critic.lr_scheduler is not None:
                self.critic.lr_scheduler.step()
                
        if self.is_main_process:
            logger.info("Distributed training completed!")
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """
        保存检查点（只在主进程执行）
        
        Args:
            epoch: 当前epoch
            is_best: 是否为最佳模型
        """
        if not self.is_main_process:
            return
            
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'best_performance': self.best_performance,
            'policy_state_dict': self.policy.module.state_dict(),  # 注意使用.module
            'critic_state_dict': self.critic.q_network.module.state_dict(),
            'policy_optimizer_state_dict': self.policy_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic.optimizer.state_dict(),
            'config': self.config
        }
        
        # 添加学习率调度器状态
        if self.policy_scheduler is not None:
            checkpoint['policy_scheduler_state_dict'] = self.policy_scheduler.state_dict()
        if self.critic.lr_scheduler is not None:
            checkpoint['critic_scheduler_state_dict'] = self.critic.lr_scheduler.state_dict()
            
        # 添加目标网络状态
        if self.config.qgpo.q_network.use_target_network:
            checkpoint['target_critic_state_dict'] = self.critic.target_q_network.module.state_dict()
            
        self.checkpoint_manager.save_checkpoint(checkpoint, epoch, is_best)


def train_distributed(rank, world_size, config, experiment_dir, resume_from=None):
    """
    分布式训练函数
    
    Args:
        rank: 当前进程rank
        world_size: 总进程数
        config: 配置字典
        experiment_dir: 实验目录
        resume_from: 恢复训练的检查点路径
    """
    # 设置分布式环境
    setup_distributed(rank, world_size)
    
    # 设置日志
    setup_logging(rank)
    logger = logging.getLogger('DistributedTraining')
    
    try:
        # 创建分布式算法实例
        algorithm = DistributedQGPOAlgorithm(config, rank, world_size)
        
        # 只在主进程记录模型信息
        if rank == 0:
            model_info = algorithm.get_model_info()
            logger.info(f"Model info: {model_info}")
        
        # 恢复训练（如果指定）
        start_epoch = 0
        if resume_from and rank == 0:
            logger.info(f"Resuming training from: {resume_from}")
            checkpoint_data = algorithm.load_checkpoint(resume_from)
            start_epoch = checkpoint_data.get('epoch', 0) + 1
            logger.info(f"Resumed from epoch {start_epoch}")
            
        # 同步开始epoch
        start_epoch_tensor = torch.tensor(start_epoch, device=f'cuda:{rank}')
        dist.broadcast(start_epoch_tensor, src=0)
        start_epoch = start_epoch_tensor.item()
            
        # 开始训练
        num_epochs = config.qgpo.training.max_epochs
        if rank == 0:
            logger.info(f"Training for {num_epochs} epochs on {world_size} GPUs (starting from epoch {start_epoch})")
        
        algorithm.train(
            num_epochs=num_epochs,
            start_epoch=start_epoch
        )
        
        # 训练完成后的处理（只在主进程）
        if rank == 0:
            logger.info("Distributed training completed successfully!")
            
    except Exception as e:
        logger.error(f"Training failed on rank {rank}: {e}")
        raise
    finally:
        # 清理分布式环境
        cleanup_distributed()


def run_distributed_training(rank: int, world_size: int, config: Dict[str, Any], 
                           experiment_dir: str, resume_from: Optional[str] = None):
    """
    运行分布式训练
    
    Args:
        rank: 当前进程rank
        world_size: 总进程数
        config: 配置字典
        experiment_dir: 实验目录
        resume_from: 恢复训练的检查点路径
    """
    logger = logging.getLogger('DistributedTraining')
    
    try:
        # 初始化分布式环境
        setup_distributed(rank, world_size, config.qgpo.training.backend)
        
        if rank == 0:
            logger.info(f"Starting distributed training on {world_size} GPUs")
            logger.info(f"Experiment directory: {experiment_dir}")
        
        # 创建分布式算法实例
        if rank == 0:
            logger.info("Creating DistributedQGPOAlgorithm instance...")
        
        algorithm = DistributedQGPOAlgorithm(
            config=config,
            rank=rank,
            world_size=world_size,
            experiment_dir=experiment_dir
        )
        
        if rank == 0:
            logger.info("DistributedQGPOAlgorithm instance created successfully!")
        
        # 开始训练
        start_epoch = 0
        if resume_from and rank == 0:
            logger.info(f"Resuming training from: {resume_from}")
            checkpoint_data = algorithm.load_checkpoint(resume_from)
            start_epoch = checkpoint_data.get('epoch', 0) + 1
            logger.info(f"Resumed from epoch {start_epoch}")
            
        # 同步开始epoch
        if dist.is_initialized():
            start_epoch_tensor = torch.tensor(start_epoch, device=f'cuda:{rank}')
            dist.broadcast(start_epoch_tensor, src=0)
            start_epoch = start_epoch_tensor.item()
            
        # 开始训练
        num_epochs = config.qgpo.training.max_epochs
        if rank == 0:
            logger.info(f"Training for {num_epochs} epochs (starting from epoch {start_epoch})")
        
        algorithm.train(
            num_epochs=num_epochs,
            start_epoch=start_epoch
        )
        
        # 训练完成后的处理（只在主进程）
        if rank == 0:
            logger.info("Distributed training completed successfully!")
            
    except Exception as e:
        logger.error(f"Training failed on rank {rank}: {e}")
        raise
    finally:
        # 清理分布式环境
        if dist.is_initialized():
            cleanup_distributed()


def main():
    parser = argparse.ArgumentParser(description='Distributed QGPO Training Script')
    parser.add_argument('--config', type=str, required=True,
                       help='Configuration file path (.py or .json)')
    parser.add_argument('--mode', type=str, default='train',
                       choices=['train', 'test'],
                       help='Running mode')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Checkpoint path for testing or resuming training')
    parser.add_argument('--experiment-name', type=str, default=None,
                       help='Experiment name')
    parser.add_argument('--experiment-dir', type=str, default='./experiments',
                       help='Base experiment directory')
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--backend', type=str, default='nccl',
                       choices=['nccl', 'gloo'],
                       help='Distributed backend')
    
    args = parser.parse_args()
    
    # 检查是否在分布式环境中运行
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        print("Error: This script should be run with torch.distributed.launch or torchrun")
        print("Example: torchrun --nproc_per_node=8 train_distributed.py --config config.py")
        sys.exit(1)
    
    # 设置随机种子
    set_random_seeds(args.seed, rank)
    
    # 设置日志
    setup_logging(rank, args.log_level)
    logger = logging.getLogger('Main')
    
    if rank == 0:
        logger.info(f"Starting distributed training on {world_size} GPUs")
        logger.info(f"Random seed set to: {args.seed}")
    
    try:
        # 加载配置
        if rank == 0:
            logger.info(f"Loading configuration from: {args.config}")
        config = load_config_from_file(args.config)
        
        # 更新设备配置
        if hasattr(config, 'base'):
            config.base.device = f'cuda:{local_rank}'
            config.base.seed = args.seed
        
        # 创建实验目录
        experiment_dir = create_experiment_directory(args.experiment_dir, args.experiment_name, rank)
        if rank == 0:
            logger.info(f"Experiment directory: {experiment_dir}")
        
        # 保存配置
        config_save_path = os.path.join(experiment_dir, 'config.json')
        save_config(config, config_save_path, rank)
        if rank == 0:    
            logger.info(f"Configuration saved to: {config_save_path}")
        
        # 根据模式运行
        if args.mode == 'train':
            if rank == 0:
                logger.info("Starting run_distributed_training function...")
            run_distributed_training(rank, world_size, config, experiment_dir, args.checkpoint)
        elif args.mode == 'test':
            if rank == 0:
                logger.info("Test mode not implemented for distributed training")
            
        if rank == 0:
            logger.info("Program completed successfully!")
        
    except Exception as e:
        logger.error(f"Program failed on rank {rank}: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()