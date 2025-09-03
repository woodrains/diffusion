# -*- coding: utf-8 -*-
"""
检查点管理器 - 用于保存和加载模型检查点
Checkpoint Manager - For saving and loading model checkpoints
"""

import os
import json
import torch
import pickle
import shutil
from typing import Dict, Any, Optional, List, Union
from datetime import datetime
import glob
import logging


class CheckpointManager:
    """
    检查点管理器 - 管理模型检查点的保存、加载和清理
    Checkpoint Manager - Manage saving, loading and cleanup of model checkpoints
    """
    
    def __init__(self, checkpoint_dir: str, max_checkpoints: int = 5, 
                 save_best: bool = True, monitor_metric: str = 'val_performance'):
        """
        初始化检查点管理器
        
        Args:
            checkpoint_dir: 检查点保存目录
            max_checkpoints: 最大保存检查点数量
            save_best: 是否保存最佳模型
            monitor_metric: 监控的指标名称
        """
        self.checkpoint_dir = checkpoint_dir
        self.max_checkpoints = max_checkpoints
        self.save_best = save_best
        self.monitor_metric = monitor_metric
        
        # 创建目录
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # 最佳模型追踪
        self.best_metric_value = None
        self.best_checkpoint_path = None
        
        # 检查点历史
        self.checkpoint_history = []
        
        # 日志
        self.logger = logging.getLogger('CheckpointManager')
        
        # 加载历史记录
        self._load_checkpoint_history()
        
    def save_checkpoint(self, epoch: int, model_states: Dict[str, torch.nn.Module],
                       optimizer_states: Dict[str, torch.optim.Optimizer],
                       scheduler_states: Optional[Dict[str, Any]] = None,
                       metrics: Optional[Dict[str, float]] = None,
                       metadata: Optional[Dict[str, Any]] = None,
                       is_best: bool = False) -> str:
        """
        保存检查点
        
        Args:
            epoch: 当前epoch
            model_states: 模型状态字典
            optimizer_states: 优化器状态字典
            scheduler_states: 调度器状态字典
            metrics: 指标字典
            metadata: 元数据
            is_best: 是否为最佳模型
            
        Returns:
            str: 检查点文件路径
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        checkpoint_name = f'checkpoint_epoch_{epoch:04d}_{timestamp}.pth'
        checkpoint_path = os.path.join(self.checkpoint_dir, checkpoint_name)
        
        # 准备检查点数据
        checkpoint_data = {
            'epoch': epoch,
            'timestamp': timestamp,
            'model_states': {},
            'optimizer_states': {},
            'scheduler_states': scheduler_states or {},
            'metrics': metrics or {},
            'metadata': metadata or {},
            'is_best': is_best
        }
        
        # 保存模型状态
        for name, model in model_states.items():
            if hasattr(model, 'state_dict'):
                checkpoint_data['model_states'][name] = model.state_dict()
            else:
                self.logger.warning(f"Model {name} does not have state_dict method")
                
        # 保存优化器状态
        for name, optimizer in optimizer_states.items():
            if hasattr(optimizer, 'state_dict'):
                checkpoint_data['optimizer_states'][name] = optimizer.state_dict()
            else:
                self.logger.warning(f"Optimizer {name} does not have state_dict method")
                
        # 保存检查点
        try:
            torch.save(checkpoint_data, checkpoint_path)
            self.logger.info(f"Checkpoint saved: {checkpoint_path}")
            
            # 更新历史记录
            checkpoint_info = {
                'epoch': epoch,
                'path': checkpoint_path,
                'timestamp': timestamp,
                'metrics': metrics or {},
                'is_best': is_best,
                'file_size': os.path.getsize(checkpoint_path)
            }
            
            self.checkpoint_history.append(checkpoint_info)
            
            # 检查是否为最佳模型
            if self.save_best and metrics and self.monitor_metric in metrics:
                current_metric = metrics[self.monitor_metric]
                if self._is_better_metric(current_metric):
                    self.best_metric_value = current_metric
                    self.best_checkpoint_path = checkpoint_path
                    checkpoint_info['is_best'] = True
                    
                    # 保存最佳模型副本
                    best_path = os.path.join(self.checkpoint_dir, 'best_model.pth')
                    shutil.copy2(checkpoint_path, best_path)
                    self.logger.info(f"New best model saved: {best_path} (metric: {current_metric:.6f})")
                    
            # 清理旧检查点
            self._cleanup_old_checkpoints()
            
            # 保存历史记录
            self._save_checkpoint_history()
            
            return checkpoint_path
            
        except Exception as e:
            self.logger.error(f"Failed to save checkpoint: {e}")
            raise
            
    def load_checkpoint(self, checkpoint_path: str, 
                       model_states: Optional[Dict[str, torch.nn.Module]] = None,
                       optimizer_states: Optional[Dict[str, torch.optim.Optimizer]] = None,
                       scheduler_states: Optional[Dict[str, Any]] = None,
                       strict: bool = True) -> Dict[str, Any]:
        """
        加载检查点
        
        Args:
            checkpoint_path: 检查点文件路径
            model_states: 模型状态字典
            optimizer_states: 优化器状态字典
            scheduler_states: 调度器状态字典
            strict: 是否严格匹配状态字典
            
        Returns:
            Dict: 检查点数据
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
            
        try:
            # 加载检查点数据
            checkpoint_data = torch.load(checkpoint_path, map_location='cpu')
            self.logger.info(f"Checkpoint loaded: {checkpoint_path}")
            
            # 加载模型状态
            if model_states and 'model_states' in checkpoint_data:
                for name, model in model_states.items():
                    if name in checkpoint_data['model_states']:
                        try:
                            model.load_state_dict(checkpoint_data['model_states'][name], strict=strict)
                            self.logger.info(f"Model {name} state loaded")
                        except Exception as e:
                            self.logger.error(f"Failed to load model {name} state: {e}")
                            if strict:
                                raise
                    else:
                        self.logger.warning(f"Model {name} state not found in checkpoint")
                        
            # 加载优化器状态
            if optimizer_states and 'optimizer_states' in checkpoint_data:
                for name, optimizer in optimizer_states.items():
                    if name in checkpoint_data['optimizer_states']:
                        try:
                            optimizer.load_state_dict(checkpoint_data['optimizer_states'][name])
                            self.logger.info(f"Optimizer {name} state loaded")
                        except Exception as e:
                            self.logger.error(f"Failed to load optimizer {name} state: {e}")
                            if strict:
                                raise
                    else:
                        self.logger.warning(f"Optimizer {name} state not found in checkpoint")
                        
            # 加载调度器状态
            if scheduler_states and 'scheduler_states' in checkpoint_data:
                for name, scheduler in scheduler_states.items():
                    if name in checkpoint_data['scheduler_states']:
                        try:
                            scheduler.load_state_dict(checkpoint_data['scheduler_states'][name])
                            self.logger.info(f"Scheduler {name} state loaded")
                        except Exception as e:
                            self.logger.error(f"Failed to load scheduler {name} state: {e}")
                            if strict:
                                raise
                                
            return checkpoint_data
            
        except Exception as e:
            self.logger.error(f"Failed to load checkpoint: {e}")
            raise
            
    def load_best_checkpoint(self, model_states: Optional[Dict[str, torch.nn.Module]] = None,
                           optimizer_states: Optional[Dict[str, torch.optim.Optimizer]] = None,
                           scheduler_states: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """
        加载最佳检查点
        
        Args:
            model_states: 模型状态字典
            optimizer_states: 优化器状态字典
            scheduler_states: 调度器状态字典
            
        Returns:
            Optional[Dict]: 检查点数据，如果没有最佳模型则返回None
        """
        best_path = os.path.join(self.checkpoint_dir, 'best_model.pth')
        
        if os.path.exists(best_path):
            return self.load_checkpoint(best_path, model_states, optimizer_states, scheduler_states)
        elif self.best_checkpoint_path and os.path.exists(self.best_checkpoint_path):
            return self.load_checkpoint(self.best_checkpoint_path, model_states, optimizer_states, scheduler_states)
        else:
            self.logger.warning("No best checkpoint found")
            return None
            
    def load_latest_checkpoint(self, model_states: Optional[Dict[str, torch.nn.Module]] = None,
                             optimizer_states: Optional[Dict[str, torch.optim.Optimizer]] = None,
                             scheduler_states: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """
        加载最新检查点
        
        Args:
            model_states: 模型状态字典
            optimizer_states: 优化器状态字典
            scheduler_states: 调度器状态字典
            
        Returns:
            Optional[Dict]: 检查点数据，如果没有检查点则返回None
        """
        if not self.checkpoint_history:
            self.logger.warning("No checkpoints found")
            return None
            
        # 找到最新的检查点
        latest_checkpoint = max(self.checkpoint_history, key=lambda x: x['epoch'])
        
        if os.path.exists(latest_checkpoint['path']):
            return self.load_checkpoint(latest_checkpoint['path'], model_states, optimizer_states, scheduler_states)
        else:
            self.logger.warning(f"Latest checkpoint file not found: {latest_checkpoint['path']}")
            return None
            
    def get_checkpoint_list(self) -> List[Dict[str, Any]]:
        """
        获取检查点列表
        
        Returns:
            List[Dict]: 检查点信息列表
        """
        return sorted(self.checkpoint_history, key=lambda x: x['epoch'], reverse=True)
        
    def delete_checkpoint(self, checkpoint_path: str):
        """
        删除指定检查点
        
        Args:
            checkpoint_path: 检查点路径
        """
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
            self.logger.info(f"Checkpoint deleted: {checkpoint_path}")
            
            # 从历史记录中移除
            self.checkpoint_history = [cp for cp in self.checkpoint_history if cp['path'] != checkpoint_path]
            self._save_checkpoint_history()
        else:
            self.logger.warning(f"Checkpoint file not found: {checkpoint_path}")
            
    def _is_better_metric(self, current_metric: float) -> bool:
        """
        判断当前指标是否更好
        
        Args:
            current_metric: 当前指标值
            
        Returns:
            bool: 是否更好
        """
        if self.best_metric_value is None:
            return True
            
        # 假设指标越大越好（如性能分数、准确率等）
        # 如果是损失等越小越好的指标，需要在配置中指定
        if 'loss' in self.monitor_metric.lower() or 'error' in self.monitor_metric.lower():
            return current_metric < self.best_metric_value
        else:
            return current_metric > self.best_metric_value
            
    def _cleanup_old_checkpoints(self):
        """
        清理旧的检查点文件
        """
        if len(self.checkpoint_history) <= self.max_checkpoints:
            return
            
        # 按epoch排序，保留最新的检查点
        sorted_checkpoints = sorted(self.checkpoint_history, key=lambda x: x['epoch'])
        
        # 删除最旧的检查点
        checkpoints_to_delete = sorted_checkpoints[:-self.max_checkpoints]
        
        for checkpoint_info in checkpoints_to_delete:
            # 不删除最佳模型
            if checkpoint_info.get('is_best', False):
                continue
                
            checkpoint_path = checkpoint_info['path']
            if os.path.exists(checkpoint_path):
                os.remove(checkpoint_path)
                self.logger.info(f"Old checkpoint deleted: {checkpoint_path}")
                
        # 更新历史记录
        self.checkpoint_history = [cp for cp in self.checkpoint_history 
                                 if cp not in checkpoints_to_delete or cp.get('is_best', False)]
        
    def _save_checkpoint_history(self):
        """
        保存检查点历史记录
        """
        history_file = os.path.join(self.checkpoint_dir, 'checkpoint_history.json')
        
        history_data = {
            'checkpoint_history': self.checkpoint_history,
            'best_metric_value': self.best_metric_value,
            'best_checkpoint_path': self.best_checkpoint_path,
            'monitor_metric': self.monitor_metric,
            'last_updated': datetime.now().isoformat()
        }
        
        try:
            with open(history_file, 'w', encoding='utf-8') as f:
                json.dump(history_data, f, indent=2, ensure_ascii=False, default=str)
        except Exception as e:
            self.logger.error(f"Failed to save checkpoint history: {e}")
            
    def _load_checkpoint_history(self):
        """
        加载检查点历史记录
        """
        history_file = os.path.join(self.checkpoint_dir, 'checkpoint_history.json')
        
        if os.path.exists(history_file):
            try:
                with open(history_file, 'r', encoding='utf-8') as f:
                    history_data = json.load(f)
                    
                self.checkpoint_history = history_data.get('checkpoint_history', [])
                self.best_metric_value = history_data.get('best_metric_value')
                self.best_checkpoint_path = history_data.get('best_checkpoint_path')
                
                # 验证文件是否存在
                valid_checkpoints = []
                for cp in self.checkpoint_history:
                    if os.path.exists(cp['path']):
                        valid_checkpoints.append(cp)
                    else:
                        self.logger.warning(f"Checkpoint file not found: {cp['path']}")
                        
                self.checkpoint_history = valid_checkpoints
                
                self.logger.info(f"Loaded {len(self.checkpoint_history)} checkpoint records")
                
            except Exception as e:
                self.logger.error(f"Failed to load checkpoint history: {e}")
                self.checkpoint_history = []
                
    def export_checkpoint_info(self) -> Dict[str, Any]:
        """
        导出检查点信息
        
        Returns:
            Dict: 检查点信息
        """
        return {
            'checkpoint_dir': self.checkpoint_dir,
            'max_checkpoints': self.max_checkpoints,
            'monitor_metric': self.monitor_metric,
            'best_metric_value': self.best_metric_value,
            'best_checkpoint_path': self.best_checkpoint_path,
            'total_checkpoints': len(self.checkpoint_history),
            'checkpoint_history': self.checkpoint_history
        }
        
    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """
        列出所有检查点
        
        Returns:
            List: 检查点信息列表
        """
        return self.checkpoint_history.copy()
        
    def get_disk_usage(self) -> Dict[str, Union[int, float]]:
        """
        获取磁盘使用情况
        
        Returns:
            Dict: 磁盘使用信息
        """
        total_size = 0
        file_count = 0
        
        for checkpoint_info in self.checkpoint_history:
            if os.path.exists(checkpoint_info['path']):
                total_size += checkpoint_info.get('file_size', 0)
                file_count += 1
                
        return {
            'total_size_bytes': total_size,
            'total_size_mb': total_size / (1024 * 1024),
            'total_size_gb': total_size / (1024 * 1024 * 1024),
            'file_count': file_count,
            'avg_size_mb': (total_size / file_count / (1024 * 1024)) if file_count > 0 else 0
        }


if __name__ == "__main__":
    # 测试检查点管理器
    import tempfile
    import shutil
    
    # 创建临时目录
    temp_dir = tempfile.mkdtemp()
    
    try:
        # 创建检查点管理器
        checkpoint_manager = CheckpointManager(temp_dir, max_checkpoints=3)
        
        # 创建模拟模型和优化器
        model = torch.nn.Linear(10, 1)
        optimizer = torch.optim.Adam(model.parameters())
        
        # 保存几个检查点
        for epoch in range(5):
            metrics = {
                'val_performance': 0.5 + epoch * 0.1,
                'train_loss': 1.0 - epoch * 0.1
            }
            
            checkpoint_path = checkpoint_manager.save_checkpoint(
                epoch=epoch,
                model_states={'model': model},
                optimizer_states={'optimizer': optimizer},
                metrics=metrics
            )
            
            print(f"Saved checkpoint: {checkpoint_path}")
            
        # 测试加载
        print("\nTesting checkpoint loading...")
        
        # 加载最佳模型
        best_data = checkpoint_manager.load_best_checkpoint(
            model_states={'model': model},
            optimizer_states={'optimizer': optimizer}
        )
        
        if best_data:
            print(f"Best model loaded from epoch {best_data['epoch']}")
            
        # 获取检查点列表
        checkpoint_list = checkpoint_manager.get_checkpoint_list()
        print(f"\nCheckpoint list: {len(checkpoint_list)} checkpoints")
        
        # 获取磁盘使用情况
        disk_usage = checkpoint_manager.get_disk_usage()
        print(f"Disk usage: {disk_usage['total_size_mb']:.2f} MB")
        
        # 导出信息
        info = checkpoint_manager.export_checkpoint_info()
        print(f"Checkpoint info: {info['total_checkpoints']} total checkpoints")
        
    finally:
        # 清理临时目录
        shutil.rmtree(temp_dir)
        print(f"\nTest completed. Temporary directory cleaned: {temp_dir}")