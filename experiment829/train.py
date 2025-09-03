#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主训练脚本 - 基于QGPO的Soter优化训练
Main Training Script - QGPO-based Soter optimization training

使用方法:
    python train.py --config config.py --mode train
    python train.py --config config.py --mode test --checkpoint path/to/checkpoint.pth
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
from typing import Dict, Any, Optional
import logging
from datetime import datetime

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入项目模块
from config import (
    get_base_config, get_environment_config, get_qgpo_config,
    get_dataset_config, get_evaluation_config
)
from algorithms import QGPOAlgorithm
from utils import Logger, MetricsTracker, CheckpointManager


def setup_logging(log_level: str = 'INFO'):
    """
    设置全局日志配置
    
    Args:
        log_level: 日志级别
    """
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f'Invalid log level: {log_level}')
        
    logging.basicConfig(
        level=numeric_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def set_random_seeds(seed: int):
    """
    设置随机种子以确保可重现性
    
    Args:
        seed: 随机种子
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    
    # 设置确定性算法（可能影响性能）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_experiment_directory(base_dir: str, experiment_name: Optional[str] = None) -> str:
    """
    创建实验目录
    
    Args:
        base_dir: 基础目录
        experiment_name: 实验名称
        
    Returns:
        str: 实验目录路径
    """
    if experiment_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        experiment_name = f'qgpo_soter_{timestamp}'
        
    experiment_dir = os.path.join(base_dir, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)
    
    # 创建子目录
    subdirs = ['logs', 'checkpoints', 'results', 'plots']
    for subdir in subdirs:
        os.makedirs(os.path.join(experiment_dir, subdir), exist_ok=True)
        
    return experiment_dir


def save_config(config: Dict[str, Any], save_path: str):
    """
    保存配置文件
    
    Args:
        config: 配置字典
        save_path: 保存路径
    """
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


def train_model(config: Dict[str, Any], experiment_dir: str, resume_from: Optional[str] = None):
    """
    训练模型
    
    Args:
        config: 配置字典
        experiment_dir: 实验目录
        resume_from: 恢复训练的检查点路径
    """
    logger = logging.getLogger('TrainModel')
    logger.info("Starting QGPO-Soter training...")
    
    # 创建工具实例
    log_dir = os.path.join(experiment_dir, 'logs')
    checkpoint_dir = os.path.join(experiment_dir, 'checkpoints')
    
    train_logger = Logger(log_dir)
    metrics_tracker = MetricsTracker(config.get('moving_avg_window', 100))
    checkpoint_manager = CheckpointManager(
        checkpoint_dir, 
        max_checkpoints=config.get('max_checkpoints', 5),
        monitor_metric=config.get('monitor_metric', 'val_performance')
    )
    
    # 记录配置和实验信息
    train_logger.log_hyperparameters(config)
    
    # 创建QGPO算法实例
    try:
        algorithm = QGPOAlgorithm(config)
        
        # 记录模型信息
        model_info = algorithm.get_model_info()
        train_logger.log_model_info(model_info)
        logger.info(f"Model info: {model_info}")
        
        # 恢复训练（如果指定）
        start_epoch = 0
        if resume_from:
            logger.info(f"Resuming training from: {resume_from}")
            checkpoint_data = algorithm.load_checkpoint(resume_from)
            start_epoch = checkpoint_data.get('epoch', 0) + 1
            logger.info(f"Resumed from epoch {start_epoch}")
            
        # 开始训练
        num_epochs = config.qgpo.training.max_epochs
        logger.info(f"Training for {num_epochs} epochs (starting from epoch {start_epoch})")
        
        algorithm.train(
            num_epochs=num_epochs,
            start_epoch=start_epoch
        )
        
        # 训练完成后的处理
        logger.info("Training completed successfully!")
        
        # 保存最终结果
        final_metrics = metrics_tracker.get_latest_metrics()
        best_metrics = metrics_tracker.get_best_metrics()
        
        results = {
            'training_completed': True,
            'total_epochs': num_epochs,
            'final_metrics': final_metrics,
            'best_metrics': best_metrics,
            'model_info': model_info,
            'config': config
        }
        
        results_file = os.path.join(experiment_dir, 'results', 'training_results.json')
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
            
        # 记录实验总结
        experiment_summary = {
            'status': 'completed',
            'total_epochs': num_epochs,
            'best_performance': best_metrics.get('best_val_performance', 0.0),
            'final_performance': final_metrics.get('val_performance', 0.0),
            'training_time': metrics_tracker.get_training_efficiency()['total_training_time']
        }
        
        train_logger.log_experiment_summary(experiment_summary)
        
        logger.info(f"Results saved to: {results_file}")
        logger.info(f"Best performance: {best_metrics.get('best_val_performance', 0.0):.4f}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        
        # 记录失败信息
        error_summary = {
            'status': 'failed',
            'error_message': str(e),
            'error_type': type(e).__name__
        }
        
        train_logger.log_experiment_summary(error_summary)
        raise


def test_model(config: Dict[str, Any], experiment_dir: str, checkpoint_path: str):
    """
    测试模型
    
    Args:
        config: 配置字典
        experiment_dir: 实验目录
        checkpoint_path: 检查点路径
    """
    logger = logging.getLogger('TestModel')
    logger.info("Starting QGPO-Soter testing...")
    
    # 创建工具实例
    log_dir = os.path.join(experiment_dir, 'logs')
    test_logger = Logger(log_dir)
    
    # 创建QGPO算法实例
    try:
        algorithm = QGPOAlgorithm(config)
        
        # 加载模型
        logger.info(f"Loading model from: {checkpoint_path}")
        algorithm.load_model(checkpoint_path)
        
        # 运行测试
        test_results = algorithm.test(
            num_episodes=config.get('test_episodes', 100),
            save_trajectories=config.get('save_test_trajectories', True)
        )
        
        # 保存测试结果
        results_file = os.path.join(experiment_dir, 'results', 'test_results.json')
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(test_results, f, indent=2, ensure_ascii=False, default=str)
            
        logger.info(f"Test results saved to: {results_file}")
        logger.info(f"Test performance: {test_results.get('avg_performance', 0.0):.4f}")
        
        return test_results
        
    except Exception as e:
        logger.error(f"Testing failed: {e}")
        raise


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='QGPO-Soter Training and Testing')
    
    parser.add_argument('--config', type=str, default='config.py',
                       help='Configuration file path')
    parser.add_argument('--mode', type=str, choices=['train', 'test'], default='train',
                       help='Running mode: train or test')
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
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    
    args = parser.parse_args()
    
    # 设置日志
    setup_logging(args.log_level)
    logger = logging.getLogger('Main')
    
    # 设置随机种子
    set_random_seeds(args.seed)
    logger.info(f"Random seed set to: {args.seed}")
    
    # 设置设备
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    logger.info(f"Using device: {device}")
    
    try:
        # 加载配置
        logger.info(f"Loading configuration from: {args.config}")
        config = load_config_from_file(args.config)
        
        # 调试：打印配置结构
        logger.info(f"Config type: {type(config)}")
        logger.info(f"Config keys: {list(config.keys()) if hasattr(config, 'keys') else 'No keys method'}")
        if hasattr(config, 'base'):
            logger.info(f"Config.base type: {type(config.base)}")
            logger.info(f"Config.base keys: {list(config.base.keys()) if hasattr(config.base, 'keys') else 'No keys method'}")
        else:
            logger.info("Config.base does not exist")
        
        # 更新设备配置
        if hasattr(config, 'base'):
            config.base.device = device
            config.base.seed = args.seed
        else:
            logger.warning("Config.base not found, cannot set device and seed")
        
        # 创建实验目录
        experiment_dir = create_experiment_directory(args.experiment_dir, args.experiment_name)
        logger.info(f"Experiment directory: {experiment_dir}")
        
        # 保存配置
        config_save_path = os.path.join(experiment_dir, 'config.json')
        save_config(config, config_save_path)
        logger.info(f"Configuration saved to: {config_save_path}")
        
        # 根据模式运行
        if args.mode == 'train':
            train_model(config, experiment_dir, args.checkpoint)
        elif args.mode == 'test':
            if args.checkpoint is None:
                # 尝试使用最佳模型
                checkpoint_path = os.path.join(experiment_dir, 'checkpoints', 'best_model.pth')
                if not os.path.exists(checkpoint_path):
                    raise ValueError("No checkpoint specified and no best model found")
            else:
                checkpoint_path = args.checkpoint
                
            test_model(config, experiment_dir, checkpoint_path)
            
        logger.info("Program completed successfully!")
        
    except Exception as e:
        logger.error(f"Program failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()