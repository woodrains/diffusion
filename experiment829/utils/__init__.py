# -*- coding: utf-8 -*-
"""
工具模块 - 提供日志、指标追踪、检查点管理等工具
Utils Module - Provides logging, metrics tracking, checkpoint management and other utilities

作者: QGPO-Soter团队
版本: 1.0.0
"""

from .logger import Logger
from .metrics import MetricsTracker, MovingAverage, MetricResult
from .checkpoint import CheckpointManager

__version__ = "1.0.0"
__author__ = "QGPO-Soter Team"
__description__ = "Utilities for QGPO-based Soter optimization"

# 导出的类和函数
__all__ = [
    # 日志相关
    'Logger',
    
    # 指标追踪相关
    'MetricsTracker',
    'MovingAverage', 
    'MetricResult',
    
    # 检查点管理相关
    'CheckpointManager',
]

# 模块信息
MODULE_INFO = {
    'name': 'utils',
    'version': __version__,
    'author': __author__,
    'description': __description__,
    'components': {
        'logger': 'Training process logging and visualization',
        'metrics': 'Metrics tracking and analysis',
        'checkpoint': 'Model checkpoint management'
    }
}


def get_module_info():
    """
    获取模块信息
    
    Returns:
        Dict: 模块信息字典
    """
    return MODULE_INFO


def create_default_logger(log_dir: str):
    """
    创建默认日志记录器
    
    Args:
        log_dir: 日志目录
        
    Returns:
        Logger: 日志记录器实例
    """
    return Logger(log_dir)


def create_default_metrics_tracker(window_size: int = 100):
    """
    创建默认指标追踪器
    
    Args:
        window_size: 移动平均窗口大小
        
    Returns:
        MetricsTracker: 指标追踪器实例
    """
    return MetricsTracker(window_size)


def create_default_checkpoint_manager(checkpoint_dir: str, max_checkpoints: int = 5):
    """
    创建默认检查点管理器
    
    Args:
        checkpoint_dir: 检查点目录
        max_checkpoints: 最大检查点数量
        
    Returns:
        CheckpointManager: 检查点管理器实例
    """
    return CheckpointManager(checkpoint_dir, max_checkpoints)