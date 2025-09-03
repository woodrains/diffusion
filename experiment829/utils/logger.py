# -*- coding: utf-8 -*-
"""
日志记录器 - 用于记录训练过程中的日志和指标
Logger - For logging training process and metrics
"""

import os
import json
import time
import logging
from typing import Dict, Any, Optional
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

# 设置matplotlib后端
plt.switch_backend('Agg')
sns.set_style("whitegrid")


class Logger:
    """
    日志记录器 - 记录训练过程中的各种信息
    Logger - Record various information during training process
    """
    
    def __init__(self, log_dir: str, log_level: int = logging.INFO):
        self.log_dir = log_dir
        self.log_level = log_level
        
        # 创建日志目录
        os.makedirs(log_dir, exist_ok=True)
        
        # 设置日志文件
        self.log_file = os.path.join(log_dir, 'training.log')
        self.metrics_file = os.path.join(log_dir, 'metrics.json')
        self.plots_dir = os.path.join(log_dir, 'plots')
        
        os.makedirs(self.plots_dir, exist_ok=True)
        
        # 配置日志记录器
        self._setup_logger()
        
        # 指标存储
        self.metrics_history = defaultdict(list)
        self.epoch_times = []
        
        self.logger.info(f"Logger initialized. Log directory: {log_dir}")
        
    def _setup_logger(self):
        """
        设置日志记录器
        """
        # 创建logger
        self.logger = logging.getLogger('QGPOLogger')
        self.logger.setLevel(self.log_level)
        
        # 清除已有的处理器
        self.logger.handlers.clear()
        
        # 文件处理器
        file_handler = logging.FileHandler(self.log_file, mode='a', encoding='utf-8')
        file_handler.setLevel(self.log_level)
        
        # 控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(self.log_level)
        
        # 格式化器
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # 添加处理器
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
    def log_metrics(self, epoch: int, train_metrics: Dict[str, float], 
                   val_metrics: Optional[Dict[str, float]] = None):
        """
        记录训练指标
        
        Args:
            epoch: 当前epoch
            train_metrics: 训练指标
            val_metrics: 验证指标
        """
        timestamp = datetime.now().isoformat()
        
        # 记录到历史
        self.metrics_history['epoch'].append(epoch)
        self.metrics_history['timestamp'].append(timestamp)
        
        # 记录训练指标
        for key, value in train_metrics.items():
            self.metrics_history[f'train_{key}'].append(value)
            
        # 记录验证指标
        if val_metrics:
            for key, value in val_metrics.items():
                self.metrics_history[f'val_{key}'].append(value)
                
        # 保存到文件
        self._save_metrics()
        
        # 生成图表
        if epoch % 10 == 0:  # 每10个epoch生成一次图表
            self._plot_metrics()
            
    def _save_metrics(self):
        """
        保存指标到JSON文件
        """
        # 转换numpy类型为Python原生类型
        metrics_to_save = {}
        for key, values in self.metrics_history.items():
            if isinstance(values, list):
                metrics_to_save[key] = [float(v) if isinstance(v, (np.integer, np.floating)) else v for v in values]
            else:
                metrics_to_save[key] = values
                
        with open(self.metrics_file, 'w', encoding='utf-8') as f:
            json.dump(metrics_to_save, f, indent=2, ensure_ascii=False)
            
    def _plot_metrics(self):
        """
        生成指标图表
        """
        if len(self.metrics_history['epoch']) < 2:
            return
            
        epochs = self.metrics_history['epoch']
        
        # 损失曲线
        self._plot_losses(epochs)
        
        # Q值曲线
        self._plot_q_values(epochs)
        
        # 性能曲线
        self._plot_performance(epochs)
        
        # 学习率曲线
        self._plot_learning_rates(epochs)
        
    def _plot_losses(self, epochs):
        """
        绘制损失曲线
        
        Args:
            epochs: epoch列表
        """
        plt.figure(figsize=(12, 8))
        
        # 策略损失
        if 'train_policy_loss' in self.metrics_history:
            plt.subplot(2, 2, 1)
            plt.plot(epochs, self.metrics_history['train_policy_loss'], label='Policy Loss', color='blue')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Policy Loss')
            plt.legend()
            plt.grid(True)
            
        # Critic损失
        if 'train_critic_loss' in self.metrics_history:
            plt.subplot(2, 2, 2)
            plt.plot(epochs, self.metrics_history['train_critic_loss'], label='Critic Loss', color='red')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Critic Loss')
            plt.legend()
            plt.grid(True)
            
        # 行为克隆损失
        if 'train_bc_loss' in self.metrics_history:
            plt.subplot(2, 2, 3)
            plt.plot(epochs, self.metrics_history['train_bc_loss'], label='BC Loss', color='green')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Behavior Cloning Loss')
            plt.legend()
            plt.grid(True)
            
        # 总损失对比
        plt.subplot(2, 2, 4)
        if 'train_policy_loss' in self.metrics_history:
            plt.plot(epochs, self.metrics_history['train_policy_loss'], label='Policy Loss', alpha=0.7)
        if 'train_critic_loss' in self.metrics_history:
            plt.plot(epochs, self.metrics_history['train_critic_loss'], label='Critic Loss', alpha=0.7)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Loss Comparison')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'losses.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_q_values(self, epochs):
        """
        绘制Q值曲线
        
        Args:
            epochs: epoch列表
        """
        plt.figure(figsize=(12, 6))
        
        # 训练Q值
        if 'train_q_mean' in self.metrics_history:
            plt.subplot(1, 2, 1)
            plt.plot(epochs, self.metrics_history['train_q_mean'], label='Train Q Mean', color='blue')
            if 'val_q_mean' in self.metrics_history:
                plt.plot(epochs, self.metrics_history['val_q_mean'], label='Val Q Mean', color='orange')
            plt.xlabel('Epoch')
            plt.ylabel('Q Value')
            plt.title('Q Value Mean')
            plt.legend()
            plt.grid(True)
            
        # Q值改进
        if 'val_q_improvement' in self.metrics_history:
            plt.subplot(1, 2, 2)
            plt.plot(epochs, self.metrics_history['val_q_improvement'], label='Q Improvement', color='green')
            plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
            plt.xlabel('Epoch')
            plt.ylabel('Q Improvement')
            plt.title('Q Value Improvement')
            plt.legend()
            plt.grid(True)
            
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'q_values.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_performance(self, epochs):
        """
        绘制性能曲线
        
        Args:
            epochs: epoch列表
        """
        plt.figure(figsize=(12, 8))
        
        # 回报曲线
        if 'val_avg_return' in self.metrics_history:
            plt.subplot(2, 2, 1)
            returns = self.metrics_history['val_avg_return']
            plt.plot(epochs, returns, label='Average Return', color='blue')
            if 'val_std_return' in self.metrics_history:
                stds = self.metrics_history['val_std_return']
                plt.fill_between(epochs, 
                               [r - s for r, s in zip(returns, stds)],
                               [r + s for r, s in zip(returns, stds)],
                               alpha=0.3, color='blue')
            plt.xlabel('Epoch')
            plt.ylabel('Return')
            plt.title('Episode Return')
            plt.legend()
            plt.grid(True)
            
        # 回合长度
        if 'val_avg_length' in self.metrics_history:
            plt.subplot(2, 2, 2)
            lengths = self.metrics_history['val_avg_length']
            plt.plot(epochs, lengths, label='Average Length', color='green')
            if 'val_std_length' in self.metrics_history:
                stds = self.metrics_history['val_std_length']
                plt.fill_between(epochs,
                               [l - s for l, s in zip(lengths, stds)],
                               [l + s for l, s in zip(lengths, stds)],
                               alpha=0.3, color='green')
            plt.xlabel('Epoch')
            plt.ylabel('Episode Length')
            plt.title('Episode Length')
            plt.legend()
            plt.grid(True)
            
        # 综合性能
        if 'val_performance' in self.metrics_history:
            plt.subplot(2, 2, 3)
            plt.plot(epochs, self.metrics_history['val_performance'], label='Performance', color='purple')
            plt.xlabel('Epoch')
            plt.ylabel('Performance Score')
            plt.title('Overall Performance')
            plt.legend()
            plt.grid(True)
            
        # 动作MSE
        if 'val_action_mse' in self.metrics_history:
            plt.subplot(2, 2, 4)
            plt.plot(epochs, self.metrics_history['val_action_mse'], label='Action MSE', color='red')
            plt.xlabel('Epoch')
            plt.ylabel('MSE')
            plt.title('Action Reconstruction Error')
            plt.legend()
            plt.grid(True)
            
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'performance.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_learning_rates(self, epochs):
        """
        绘制学习率曲线
        
        Args:
            epochs: epoch列表
        """
        plt.figure(figsize=(10, 6))
        
        if 'lr_policy' in self.metrics_history:
            plt.subplot(1, 2, 1)
            plt.plot(epochs, self.metrics_history['lr_policy'], label='Policy LR', color='blue')
            plt.xlabel('Epoch')
            plt.ylabel('Learning Rate')
            plt.title('Policy Learning Rate')
            plt.legend()
            plt.grid(True)
            plt.yscale('log')
            
        if 'lr_critic' in self.metrics_history:
            plt.subplot(1, 2, 2)
            plt.plot(epochs, self.metrics_history['lr_critic'], label='Critic LR', color='red')
            plt.xlabel('Epoch')
            plt.ylabel('Learning Rate')
            plt.title('Critic Learning Rate')
            plt.legend()
            plt.grid(True)
            plt.yscale('log')
            
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'learning_rates.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
    def log_hyperparameters(self, config: Dict[str, Any]):
        """
        记录超参数
        
        Args:
            config: 配置字典
        """
        hyperparams_file = os.path.join(self.log_dir, 'hyperparameters.json')
        
        with open(hyperparams_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False, default=str)
            
        self.logger.info("Hyperparameters logged")
        
    def log_model_info(self, model_info: Dict[str, Any]):
        """
        记录模型信息
        
        Args:
            model_info: 模型信息字典
        """
        model_file = os.path.join(self.log_dir, 'model_info.json')
        
        with open(model_file, 'w', encoding='utf-8') as f:
            json.dump(model_info, f, indent=2, ensure_ascii=False, default=str)
            
        self.logger.info("Model information logged")
        
    def log_experiment_summary(self, summary: Dict[str, Any]):
        """
        记录实验总结
        
        Args:
            summary: 实验总结字典
        """
        summary_file = os.path.join(self.log_dir, 'experiment_summary.json')
        
        # 添加时间戳
        summary['experiment_end_time'] = datetime.now().isoformat()
        summary['total_epochs'] = len(self.metrics_history.get('epoch', []))
        
        # 添加最佳性能
        if 'val_performance' in self.metrics_history and self.metrics_history['val_performance']:
            summary['best_performance'] = max(self.metrics_history['val_performance'])
            best_epoch = self.metrics_history['epoch'][np.argmax(self.metrics_history['val_performance'])]
            summary['best_epoch'] = best_epoch
            
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
            
        self.logger.info("Experiment summary logged")
        
    def load_metrics(self, metrics_file: Optional[str] = None):
        """
        加载历史指标
        
        Args:
            metrics_file: 指标文件路径
        """
        if metrics_file is None:
            metrics_file = self.metrics_file
            
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r', encoding='utf-8') as f:
                self.metrics_history = defaultdict(list, json.load(f))
            self.logger.info(f"Metrics loaded from {metrics_file}")
        else:
            self.logger.warning(f"Metrics file not found: {metrics_file}")
            
    def get_latest_metrics(self) -> Dict[str, float]:
        """
        获取最新的指标
        
        Returns:
            Dict: 最新指标
        """
        latest_metrics = {}
        
        for key, values in self.metrics_history.items():
            if values and key != 'timestamp':
                latest_metrics[key] = values[-1]
                
        return latest_metrics
        
    def get_best_metrics(self) -> Dict[str, float]:
        """
        获取最佳指标
        
        Returns:
            Dict: 最佳指标
        """
        best_metrics = {}
        
        # 性能指标（越大越好）
        performance_keys = ['val_performance', 'val_avg_return', 'val_q_improvement']
        for key in performance_keys:
            if key in self.metrics_history and self.metrics_history[key]:
                best_metrics[f'best_{key}'] = max(self.metrics_history[key])
                
        # 损失指标（越小越好）
        loss_keys = ['train_policy_loss', 'train_critic_loss', 'val_action_mse']
        for key in loss_keys:
            if key in self.metrics_history and self.metrics_history[key]:
                best_metrics[f'best_{key}'] = min(self.metrics_history[key])
                
        return best_metrics
        
    def info(self, message: str):
        """记录信息日志"""
        self.logger.info(message)
        
    def warning(self, message: str):
        """记录警告日志"""
        self.logger.warning(message)
        
    def error(self, message: str):
        """记录错误日志"""
        self.logger.error(message)
        
    def debug(self, message: str):
        """记录调试日志"""
        self.logger.debug(message)


if __name__ == "__main__":
    # 测试日志记录器
    import tempfile
    import shutil
    
    # 创建临时目录
    temp_dir = tempfile.mkdtemp()
    
    try:
        # 创建日志记录器
        logger = Logger(temp_dir)
        
        # 测试记录指标
        for epoch in range(10):
            train_metrics = {
                'policy_loss': np.random.random() * 0.1 + 0.05,
                'critic_loss': np.random.random() * 0.2 + 0.1,
                'q_mean': np.random.random() * 10 - 5
            }
            
            val_metrics = {
                'performance': np.random.random() * 100 + 50,
                'avg_return': np.random.random() * 200 + 100,
                'action_mse': np.random.random() * 0.01 + 0.005
            }
            
            logger.log_metrics(epoch, train_metrics, val_metrics)
            
        # 测试其他功能
        logger.log_hyperparameters({'lr': 0.001, 'batch_size': 32})
        logger.log_model_info({'total_params': 1000000, 'architecture': 'QGPO'})
        logger.log_experiment_summary({'status': 'completed', 'notes': 'test run'})
        
        print(f"Logger test completed. Files saved in: {temp_dir}")
        print(f"Latest metrics: {logger.get_latest_metrics()}")
        print(f"Best metrics: {logger.get_best_metrics()}")
        
    finally:
        # 清理临时目录
        shutil.rmtree(temp_dir)