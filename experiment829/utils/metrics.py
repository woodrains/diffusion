# -*- coding: utf-8 -*-
"""
指标追踪器 - 用于计算和追踪训练过程中的各种指标
Metrics Tracker - For calculating and tracking various metrics during training
"""

import numpy as np
import torch
from typing import Dict, List, Any, Optional, Union
from collections import defaultdict, deque
import time
from dataclasses import dataclass


@dataclass
class MetricResult:
    """
    指标结果数据类
    Metric result data class
    """
    value: float
    count: int
    timestamp: float
    metadata: Optional[Dict[str, Any]] = None


class MovingAverage:
    """
    移动平均计算器
    Moving average calculator
    """
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.values = deque(maxlen=window_size)
        
    def update(self, value: float):
        """更新移动平均值"""
        self.values.append(value)
        
    def get_average(self) -> float:
        """获取移动平均值"""
        if not self.values:
            return 0.0
        return sum(self.values) / len(self.values)
        
    def get_std(self) -> float:
        """获取标准差"""
        if len(self.values) < 2:
            return 0.0
        mean = self.get_average()
        variance = sum((x - mean) ** 2 for x in self.values) / len(self.values)
        return np.sqrt(variance)
        
    def reset(self):
        """重置"""
        self.values.clear()


class MetricsTracker:
    """
    指标追踪器 - 追踪和计算各种训练指标
    Metrics Tracker - Track and calculate various training metrics
    """
    
    def __init__(self, moving_avg_window: int = 100):
        self.moving_avg_window = moving_avg_window
        
        # 指标存储
        self.metrics = defaultdict(list)
        self.moving_averages = defaultdict(lambda: MovingAverage(moving_avg_window))
        self.counters = defaultdict(int)
        self.timers = defaultdict(float)
        
        # 特殊指标
        self.episode_returns = []
        self.episode_lengths = []
        self.q_values_history = []
        self.action_errors = []
        
        # 性能统计
        self.start_time = time.time()
        self.last_log_time = time.time()
        
    def update_metric(self, name: str, value: Union[float, torch.Tensor, np.ndarray], 
                     count: int = 1, metadata: Optional[Dict[str, Any]] = None):
        """
        更新指标
        
        Args:
            name: 指标名称
            value: 指标值
            count: 计数
            metadata: 元数据
        """
        # 转换为标量
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item() if value.numel() == 1 else value.detach().cpu().numpy().mean()
        elif isinstance(value, np.ndarray):
            value = value.mean() if value.size > 1 else float(value)
        else:
            value = float(value)
            
        # 更新指标
        result = MetricResult(
            value=value,
            count=count,
            timestamp=time.time(),
            metadata=metadata
        )
        
        self.metrics[name].append(result)
        self.moving_averages[name].update(value)
        self.counters[name] += count
        
    def update(self, name: str, value: Union[float, torch.Tensor, np.ndarray], 
               count: int = 1, metadata: Optional[Dict[str, Any]] = None):
        """
        更新指标 (update_metric的别名)
        
        Args:
            name: 指标名称
            value: 指标值
            count: 计数
            metadata: 元数据
        """
        return self.update_metric(name, value, count, metadata)
        
    def update_loss(self, loss_dict: Dict[str, Union[float, torch.Tensor]]):
        """
        更新损失指标
        
        Args:
            loss_dict: 损失字典
        """
        for name, loss in loss_dict.items():
            self.update_metric(f"loss_{name}", loss)
            
    def update_q_values(self, q_values: Union[torch.Tensor, np.ndarray]):
        """
        更新Q值统计
        
        Args:
            q_values: Q值
        """
        if isinstance(q_values, torch.Tensor):
            q_values = q_values.detach().cpu().numpy()
            
        q_mean = np.mean(q_values)
        q_std = np.std(q_values)
        q_min = np.min(q_values)
        q_max = np.max(q_values)
        
        self.update_metric("q_mean", q_mean)
        self.update_metric("q_std", q_std)
        self.update_metric("q_min", q_min)
        self.update_metric("q_max", q_max)
        
        self.q_values_history.append({
            'mean': q_mean,
            'std': q_std,
            'min': q_min,
            'max': q_max,
            'timestamp': time.time()
        })
        
    def update_episode_stats(self, returns: List[float], lengths: List[int]):
        """
        更新回合统计
        
        Args:
            returns: 回合回报列表
            lengths: 回合长度列表
        """
        if returns:
            self.episode_returns.extend(returns)
            
            # 计算统计量
            avg_return = np.mean(returns)
            std_return = np.std(returns)
            min_return = np.min(returns)
            max_return = np.max(returns)
            
            self.update_metric("episode_return_mean", avg_return)
            self.update_metric("episode_return_std", std_return)
            self.update_metric("episode_return_min", min_return)
            self.update_metric("episode_return_max", max_return)
            
        if lengths:
            self.episode_lengths.extend(lengths)
            
            # 计算统计量
            avg_length = np.mean(lengths)
            std_length = np.std(lengths)
            min_length = np.min(lengths)
            max_length = np.max(lengths)
            
            self.update_metric("episode_length_mean", avg_length)
            self.update_metric("episode_length_std", std_length)
            self.update_metric("episode_length_min", min_length)
            self.update_metric("episode_length_max", max_length)
            
    def update_action_error(self, predicted_actions: Union[torch.Tensor, np.ndarray],
                           true_actions: Union[torch.Tensor, np.ndarray]):
        """
        更新动作预测误差
        
        Args:
            predicted_actions: 预测动作
            true_actions: 真实动作
        """
        if isinstance(predicted_actions, torch.Tensor):
            predicted_actions = predicted_actions.detach().cpu().numpy()
        if isinstance(true_actions, torch.Tensor):
            true_actions = true_actions.detach().cpu().numpy()
            
        # 计算各种误差指标
        mse = np.mean((predicted_actions - true_actions) ** 2)
        mae = np.mean(np.abs(predicted_actions - true_actions))
        
        # 如果是多维动作，计算每个维度的误差
        if predicted_actions.ndim > 1:
            mse_per_dim = np.mean((predicted_actions - true_actions) ** 2, axis=0)
            mae_per_dim = np.mean(np.abs(predicted_actions - true_actions), axis=0)
            
            self.update_metric("action_mse_per_dim", mse_per_dim.mean())
            self.update_metric("action_mae_per_dim", mae_per_dim.mean())
            
        self.update_metric("action_mse", mse)
        self.update_metric("action_mae", mae)
        
        self.action_errors.append({
            'mse': mse,
            'mae': mae,
            'timestamp': time.time()
        })
        
    def update_performance_metrics(self, energy: float, latency: float, area: float,
                                 baseline_energy: float = 1.0, baseline_latency: float = 1.0,
                                 baseline_area: float = 1.0):
        """
        更新性能指标（针对Soter优化）
        
        Args:
            energy: 能耗
            latency: 延迟
            area: 面积
            baseline_energy: 基准能耗
            baseline_latency: 基准延迟
            baseline_area: 基准面积
        """
        # 计算相对改进
        energy_improvement = (baseline_energy - energy) / baseline_energy * 100
        latency_improvement = (baseline_latency - latency) / baseline_latency * 100
        area_improvement = (baseline_area - area) / baseline_area * 100
        
        # 计算综合性能分数（加权平均）
        performance_score = (energy_improvement * 0.4 + 
                           latency_improvement * 0.4 + 
                           area_improvement * 0.2)
        
        self.update_metric("energy", energy)
        self.update_metric("latency", latency)
        self.update_metric("area", area)
        self.update_metric("energy_improvement", energy_improvement)
        self.update_metric("latency_improvement", latency_improvement)
        self.update_metric("area_improvement", area_improvement)
        self.update_metric("performance_score", performance_score)
        
    def start_timer(self, name: str):
        """
        开始计时
        
        Args:
            name: 计时器名称
        """
        self.timers[f"{name}_start"] = time.time()
        
    def end_timer(self, name: str):
        """
        结束计时并记录
        
        Args:
            name: 计时器名称
        """
        start_time = self.timers.get(f"{name}_start")
        if start_time is not None:
            duration = time.time() - start_time
            self.update_metric(f"time_{name}", duration)
            del self.timers[f"{name}_start"]
            return duration
        return None
        
    def get_metric_summary(self, name: str, window: Optional[int] = None) -> Dict[str, float]:
        """
        获取指标摘要
        
        Args:
            name: 指标名称
            window: 窗口大小（最近N个值）
            
        Returns:
            Dict: 指标摘要
        """
        if name not in self.metrics:
            return {}
            
        values = [result.value for result in self.metrics[name]]
        
        if window is not None:
            values = values[-window:]
            
        if not values:
            return {}
            
        return {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
            'count': len(values),
            'latest': values[-1] if values else 0.0,
            'moving_avg': self.moving_averages[name].get_average()
        }
        
    def get_all_metrics_summary(self, window: Optional[int] = None) -> Dict[str, Dict[str, float]]:
        """
        获取所有指标摘要
        
        Args:
            window: 窗口大小
            
        Returns:
            Dict: 所有指标摘要
        """
        summary = {}
        for name in self.metrics.keys():
            summary[name] = self.get_metric_summary(name, window)
        return summary
        
    def get_latest_metrics(self) -> Dict[str, float]:
        """
        获取最新指标值
        
        Returns:
            Dict: 最新指标值
        """
        latest = {}
        for name, results in self.metrics.items():
            if results:
                latest[name] = results[-1].value
        return latest
        
    def get_moving_averages(self) -> Dict[str, float]:
        """
        获取移动平均值
        
        Returns:
            Dict: 移动平均值
        """
        return {name: ma.get_average() for name, ma in self.moving_averages.items()}
        
    def get_all_metrics_summary(self) -> Dict[str, Dict[str, float]]:
        """
        获取所有指标的统计摘要
        
        Returns:
            Dict: 所有指标的统计摘要
        """
        summary = {}
        for name, results in self.metrics.items():
            if results:
                values = [result.value for result in results]
                summary[name] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'count': len(values),
                    'latest': values[-1]
                }
        return summary
        
    def compute_q_improvement(self, baseline_q: Optional[float] = None) -> float:
        """
        计算Q值改进
        
        Args:
            baseline_q: 基准Q值
            
        Returns:
            float: Q值改进百分比
        """
        if not self.q_values_history:
            return 0.0
            
        current_q = self.q_values_history[-1]['mean']
        
        if baseline_q is None:
            # 使用第一个Q值作为基准
            baseline_q = self.q_values_history[0]['mean']
            
        if baseline_q == 0:
            return 0.0
            
        improvement = (current_q - baseline_q) / abs(baseline_q) * 100
        return improvement
        
    def compute_learning_progress(self) -> Dict[str, float]:
        """
        计算学习进度
        
        Returns:
            Dict: 学习进度指标
        """
        progress = {}
        
        # Q值进度
        if self.q_values_history:
            q_trend = self._compute_trend([q['mean'] for q in self.q_values_history[-20:]])
            progress['q_trend'] = q_trend
            
        # 损失进度
        for loss_name in ['loss_policy', 'loss_critic', 'loss_bc']:
            if loss_name in self.metrics:
                loss_values = [result.value for result in self.metrics[loss_name][-20:]]
                if loss_values:
                    loss_trend = self._compute_trend(loss_values)
                    progress[f'{loss_name}_trend'] = loss_trend
                    
        # 性能进度
        if 'performance_score' in self.metrics:
            perf_values = [result.value for result in self.metrics['performance_score'][-20:]]
            if perf_values:
                perf_trend = self._compute_trend(perf_values)
                progress['performance_trend'] = perf_trend
                
        return progress
        
    def _compute_trend(self, values: List[float]) -> float:
        """
        计算趋势（简单线性回归斜率）
        
        Args:
            values: 数值列表
            
        Returns:
            float: 趋势值
        """
        if len(values) < 2:
            return 0.0
            
        x = np.arange(len(values))
        y = np.array(values)
        
        # 计算线性回归斜率
        n = len(values)
        slope = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / (n * np.sum(x**2) - np.sum(x)**2)
        
        return slope
        
    def get_training_efficiency(self) -> Dict[str, float]:
        """
        获取训练效率指标
        
        Returns:
            Dict: 训练效率指标
        """
        current_time = time.time()
        total_time = current_time - self.start_time
        
        efficiency = {
            'total_training_time': total_time,
            'time_per_epoch': 0.0,
            'samples_per_second': 0.0,
            'gpu_utilization': 0.0  # 需要额外实现
        }
        
        # 计算每个epoch的平均时间
        if 'time_epoch' in self.metrics:
            epoch_times = [result.value for result in self.metrics['time_epoch']]
            if epoch_times:
                efficiency['time_per_epoch'] = np.mean(epoch_times)
                
        # 计算样本处理速度
        total_samples = sum(self.counters.values())
        if total_time > 0:
            efficiency['samples_per_second'] = total_samples / total_time
            
        return efficiency
        
    def reset_metrics(self, keep_history: bool = False):
        """
        重置指标
        
        Args:
            keep_history: 是否保留历史记录
        """
        if not keep_history:
            self.metrics.clear()
            self.episode_returns.clear()
            self.episode_lengths.clear()
            self.q_values_history.clear()
            self.action_errors.clear()
            
        # 重置移动平均和计数器
        for ma in self.moving_averages.values():
            ma.reset()
        self.counters.clear()
        self.timers.clear()
        
        # 重置时间
        self.start_time = time.time()
        self.last_log_time = time.time()
        
    def get_summary(self) -> Dict[str, Any]:
        """
        获取指标摘要
        
        Returns:
            Dict: 指标摘要数据
        """
        summary = {
            'latest_metrics': self.get_latest_metrics(),
            'moving_averages': self.get_moving_averages(),
            'all_metrics_summary': self.get_all_metrics_summary(),
            'learning_progress': self.compute_learning_progress(),
            'training_efficiency': self.get_training_efficiency(),
            'counters': dict(self.counters),
            'total_episodes': len(self.episode_returns),
            'total_training_time': time.time() - self.start_time
        }
        
        # 添加Q值改进
        if self.q_values_history:
            summary['q_improvement'] = self.compute_q_improvement()
            
        return summary
    
    def export_metrics(self) -> Dict[str, Any]:
        """
        导出所有指标数据
        
        Returns:
            Dict: 指标数据
        """
        export_data = {
            'metrics': {},
            'episode_returns': self.episode_returns,
            'episode_lengths': self.episode_lengths,
            'q_values_history': self.q_values_history,
            'action_errors': self.action_errors,
            'counters': dict(self.counters),
            'training_time': time.time() - self.start_time
        }
        
        # 导出指标
        for name, results in self.metrics.items():
            export_data['metrics'][name] = [
                {
                    'value': result.value,
                    'count': result.count,
                    'timestamp': result.timestamp,
                    'metadata': result.metadata
                }
                for result in results
            ]
            
        return export_data


if __name__ == "__main__":
    # 测试指标追踪器
    tracker = MetricsTracker()
    
    # 模拟训练过程
    for epoch in range(10):
        tracker.start_timer('epoch')
        
        # 模拟损失
        losses = {
            'policy': np.random.random() * 0.1,
            'critic': np.random.random() * 0.2,
            'bc': np.random.random() * 0.05
        }
        tracker.update_loss(losses)
        
        # 模拟Q值
        q_values = np.random.randn(100) * 2 + 5
        tracker.update_q_values(q_values)
        
        # 模拟回合统计
        returns = [np.random.random() * 100 + 50 for _ in range(5)]
        lengths = [np.random.randint(50, 200) for _ in range(5)]
        tracker.update_episode_stats(returns, lengths)
        
        # 模拟性能指标
        energy = np.random.random() * 0.5 + 0.5
        latency = np.random.random() * 0.3 + 0.7
        area = np.random.random() * 0.2 + 0.8
        tracker.update_performance_metrics(energy, latency, area)
        
        tracker.end_timer('epoch')
        
    # 打印结果
    print("Latest metrics:", tracker.get_latest_metrics())
    print("Moving averages:", tracker.get_moving_averages())
    print("Q improvement:", tracker.compute_q_improvement())
    print("Learning progress:", tracker.compute_learning_progress())
    print("Training efficiency:", tracker.get_training_efficiency())