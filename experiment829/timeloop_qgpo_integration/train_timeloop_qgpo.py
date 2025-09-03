#!/usr/bin/env python3
"""
Timeloop-QGPO集成训练脚本

这个脚本提供了完整的Timeloop-QGPO集成训练流程，包括：
1. 配置加载和验证
2. 数据集准备
3. 模型初始化
4. 训练循环
5. 结果保存和分析

Author: Timeloop-QGPO Integration Team
Date: 2024
"""

import os
import sys
import yaml
import argparse
import logging
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
import wandb
from typing import Dict, Any

# 添加项目路径
sys.path.append('/root/GRL-tensortuing/experiment829')
sys.path.append('/root/Soter')

# 导入集成模块
from timeloop_qgpo_integration.algorithms import TimeloopQGPOAlgorithm
from timeloop_qgpo_integration.data import SoterDatasetProcessor, create_dataloader
from timeloop_qgpo_integration.reward import TimeloopRewardCalculator
from timeloop_qgpo_integration.utils import create_optimized_batch_processor

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置字典
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 验证必要的配置项
    required_keys = ['project', 'dataset', 'timeloop', 'qgpo', 'reward', 'environment']
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required config key: {key}")
    
    return config

def setup_experiment_dir(config: Dict[str, Any]) -> str:
    """
    设置实验目录
    
    Args:
        config: 配置字典
        
    Returns:
        实验目录路径
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"timeloop_qgpo_{timestamp}"
    
    exp_dir = Path(config['experiment']['output_dir']) / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存配置
    config_save_path = exp_dir / 'config.yaml'
    with open(config_save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    
    logger.info(f"Experiment directory created: {exp_dir}")
    return str(exp_dir)

def prepare_dataset(config: Dict[str, Any]) -> tuple:
    """
    准备数据集
    
    Args:
        config: 配置字典
        
    Returns:
        (train_loader, val_loader, test_loader)
    """
    logger.info("Preparing Soter dataset...")
    
    # 初始化数据处理器
    processor = SoterDatasetProcessor(
        soter_path=config['dataset']['soter_path'],
        workload_types=config['dataset']['workload_types']
    )
    
    # 加载和处理数据
    processor.load_data()
    processor.preprocess_data(
        normalize=config['dataset']['preprocessing']['normalize'],
        align_dimensions=config['dataset']['preprocessing']['align_dimensions']
    )
    
    # 创建数据加载器
    train_loader = create_dataloader(
        processor,
        split='train',
        batch_size=config['qgpo']['training']['batch_size'],
        shuffle=True
    )
    
    val_loader = create_dataloader(
        processor,
        split='val',
        batch_size=config['qgpo']['training']['batch_size'],
        shuffle=False
    )
    
    test_loader = create_dataloader(
        processor,
        split='test',
        batch_size=config['qgpo']['training']['batch_size'],
        shuffle=False
    )
    
    logger.info(f"Dataset prepared: train={len(train_loader)}, val={len(val_loader)}, test={len(test_loader)}")
    return train_loader, val_loader, test_loader, processor

def initialize_algorithm(config: Dict[str, Any], device: str) -> TimeloopQGPOAlgorithm:
    """
    初始化Timeloop-QGPO算法
    
    Args:
        config: 配置字典
        device: 计算设备
        
    Returns:
        算法实例
    """
    logger.info("Initializing Timeloop-QGPO algorithm...")
    
    algorithm = TimeloopQGPOAlgorithm(
        config=config,
        device=device
    )
    
    logger.info("Algorithm initialized successfully")
    return algorithm

def train_model(algorithm: TimeloopQGPOAlgorithm, 
                train_loader, val_loader, 
                config: Dict[str, Any], 
                exp_dir: str) -> Dict[str, Any]:
    """
    训练模型
    
    Args:
        algorithm: 算法实例
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        config: 配置字典
        exp_dir: 实验目录
        
    Returns:
        训练结果
    """
    logger.info("Starting training...")
    
    # 训练配置
    num_epochs = config['qgpo']['training']['num_epochs']
    save_interval = config['experiment']['save_interval']
    eval_interval = config['experiment']['eval_interval']
    
    # 训练历史
    train_history = []
    val_history = []
    
    best_val_reward = float('-inf')
    
    for epoch in range(num_epochs):
        logger.info(f"Epoch {epoch+1}/{num_epochs}")
        
        # 训练一个epoch
        train_metrics = algorithm.train_epoch(train_loader)
        train_history.append(train_metrics)
        
        # 记录训练指标
        logger.info(f"Train metrics: {train_metrics}")
        
        # 验证
        if (epoch + 1) % eval_interval == 0:
            val_metrics = algorithm.validate(val_loader)
            val_history.append(val_metrics)
            
            logger.info(f"Validation metrics: {val_metrics}")
            
            # 保存最佳模型
            val_reward = val_metrics.get('combined_reward', val_metrics.get('reward_mean', 0))
            if val_reward > best_val_reward:
                best_val_reward = val_reward
                best_model_path = os.path.join(exp_dir, 'best_model.pth')
                algorithm.save_model(best_model_path)
                logger.info(f"New best model saved: {best_model_path}")
        
        # 定期保存检查点
        if (epoch + 1) % save_interval == 0:
            checkpoint_path = os.path.join(exp_dir, f'checkpoint_epoch_{epoch+1}.pth')
            algorithm.save_model(checkpoint_path)
            logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        # 记录到wandb（如果启用）
        if config.get('logging', {}).get('use_wandb', False):
            wandb.log({
                'epoch': epoch + 1,
                **{f'train_{k}': v for k, v in train_metrics.items()},
                **{f'val_{k}': v for k, v in val_metrics.items()} if val_metrics else {}
            })
    
    # 保存最终模型
    final_model_path = os.path.join(exp_dir, 'final_model.pth')
    algorithm.save_model(final_model_path)
    
    # 保存训练历史
    history = {
        'train_history': train_history,
        'val_history': val_history,
        'best_val_reward': best_val_reward
    }
    
    history_path = os.path.join(exp_dir, 'training_history.yaml')
    with open(history_path, 'w', encoding='utf-8') as f:
        yaml.dump(history, f, default_flow_style=False)
    
    logger.info("Training completed")
    return history

def evaluate_model(algorithm: TimeloopQGPOAlgorithm, 
                   test_loader, 
                   config: Dict[str, Any], 
                   exp_dir: str) -> Dict[str, Any]:
    """
    评估模型
    
    Args:
        algorithm: 算法实例
        test_loader: 测试数据加载器
        config: 配置字典
        exp_dir: 实验目录
        
    Returns:
        评估结果
    """
    logger.info("Evaluating model...")
    
    # 加载最佳模型
    best_model_path = os.path.join(exp_dir, 'best_model.pth')
    if os.path.exists(best_model_path):
        algorithm.load_model(best_model_path)
        logger.info(f"Loaded best model from {best_model_path}")
    
    # 测试评估
    test_metrics = algorithm.validate(test_loader)
    
    # 获取Timeloop性能统计
    timeloop_stats = algorithm.timeloop_reward_calculator.get_statistics()
    
    eval_results = {
        'test_metrics': test_metrics,
        'timeloop_stats': timeloop_stats
    }
    
    # 保存评估结果
    eval_path = os.path.join(exp_dir, 'evaluation_results.yaml')
    with open(eval_path, 'w', encoding='utf-8') as f:
        yaml.dump(eval_results, f, default_flow_style=False)
    
    logger.info(f"Evaluation completed: {test_metrics}")
    return eval_results

def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='Timeloop-QGPO Integration Training')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--device', type=str, default='auto', help='计算设备 (cpu/cuda/auto)')
    parser.add_argument('--debug', action='store_true', help='启用调试模式')
    
    args = parser.parse_args()
    
    # 设置调试模式
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # 确定设备
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    logger.info(f"Using device: {device}")
    
    try:
        # 加载配置
        config = load_config(args.config)
        logger.info(f"Config loaded from {args.config}")
        
        # 设置实验目录
        exp_dir = setup_experiment_dir(config)
        
        # 初始化wandb（如果启用）
        if config.get('logging', {}).get('use_wandb', False):
            wandb.init(
                project=config['project']['name'],
                name=f"timeloop_qgpo_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                config=config
            )
        
        # 准备数据集
        train_loader, val_loader, test_loader, processor = prepare_dataset(config)
        
        # 初始化算法
        algorithm = initialize_algorithm(config, device)
        
        # 训练模型
        train_history = train_model(algorithm, train_loader, val_loader, config, exp_dir)
        
        # 评估模型
        eval_results = evaluate_model(algorithm, test_loader, config, exp_dir)
        
        # 生成最终报告
        final_report = {
            'experiment_dir': exp_dir,
            'config': config,
            'train_history': train_history,
            'eval_results': eval_results,
            'device': device
        }
        
        report_path = os.path.join(exp_dir, 'final_report.yaml')
        with open(report_path, 'w', encoding='utf-8') as f:
            yaml.dump(final_report, f, default_flow_style=False)
        
        logger.info(f"Training completed successfully. Results saved to {exp_dir}")
        
        # 关闭wandb
        if config.get('logging', {}).get('use_wandb', False):
            wandb.finish()
            
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise

if __name__ == '__main__':
    main()