"""
实验日志系统：TensorBoard + W&B 集成
支持指标分解、缓存命中率、采样温度等详细记录
"""

import os
import json
import time
import torch
import numpy as np
from typing import Dict, Any, Optional, List, Union
from collections import defaultdict
import logging

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False


class ExperimentLogger:
    """统一的实验日志记录器"""
    
    def __init__(self,
                 experiment_name: str,
                 project_name: str = "GRL-TensorTuring",
                 log_dir: str = "/root/GRL-tensortuing/experiment930/logs",
                 use_wandb: bool = True,
                 use_tensorboard: bool = True,
                 wandb_mode: str = "offline",  # 默认离线模式
                 config: Optional[Dict] = None):
        
        self.experiment_name = experiment_name
        self.project_name = project_name
        self.log_dir = log_dir
        self.use_wandb = use_wandb
        self.use_tensorboard = use_tensorboard
        self.start_time = time.time()
        
        # 创建日志目录
        os.makedirs(log_dir, exist_ok=True)
        
        # 本地日志缓存
        self.metrics_cache = defaultdict(list)
        self.config_cache = config or {}
        
        # 初始化 TensorBoard
        self.tb_writer = None
        if use_tensorboard and TENSORBOARD_AVAILABLE:
            tb_dir = os.path.join(log_dir, "tensorboard", experiment_name)
            self.tb_writer = SummaryWriter(tb_dir)
            print(f"📊 TensorBoard 日志: {tb_dir}")
        
        # 初始化 W&B
        self.wandb_run = None
        if use_wandb and WANDB_AVAILABLE:
            try:
                self.wandb_run = wandb.init(
                    project=project_name,
                    name=experiment_name,
                    config=config,
                    mode=wandb_mode,  # offline/online/disabled
                    dir=log_dir
                )
                print(f"🌐 W&B 初始化: {wandb_mode} 模式")
            except Exception as e:
                print(f"⚠️  W&B 初始化失败: {e}")
                self.wandb_run = None
        
        # 设置本地日志
        self.local_log_path = os.path.join(log_dir, f"{experiment_name}_metrics.json")
        
        print(f"📝 本地日志: {self.local_log_path}")
    
    def log_metrics(self, metrics: Dict[str, Union[float, int]], step: int, prefix: str = ""):
        """记录指标"""
        timestamp = time.time()
        
        # 添加前缀
        if prefix:
            prefixed_metrics = {f"{prefix}/{k}": v for k, v in metrics.items()}
        else:
            prefixed_metrics = metrics.copy()
        
        # 缓存到本地
        for key, value in prefixed_metrics.items():
            self.metrics_cache[key].append({
                'step': step,
                'value': value,
                'timestamp': timestamp
            })
        
        # TensorBoard 记录
        if self.tb_writer:
            for key, value in prefixed_metrics.items():
                if isinstance(value, (int, float)) and not (np.isnan(value) or np.isinf(value)):
                    self.tb_writer.add_scalar(key, value, step)
        
        # W&B 记录
        if self.wandb_run:
            try:
                wandb_metrics = {k: v for k, v in prefixed_metrics.items() 
                               if isinstance(v, (int, float)) and not (np.isnan(v) or np.isinf(v))}
                if wandb_metrics:
                    self.wandb_run.log(wandb_metrics, step=step)
            except Exception as e:
                print(f"⚠️  W&B 记录失败: {e}")
    
    def log_hyperparameters(self, hparams: Dict[str, Any]):
        """记录超参数"""
        self.config_cache.update(hparams)
        
        if self.tb_writer:
            # TensorBoard的hparams需要特殊处理
            try:
                # 只记录数值型超参数
                numeric_hparams = {k: v for k, v in hparams.items() 
                                 if isinstance(v, (int, float, bool))}
                if numeric_hparams:
                    self.tb_writer.add_hparams(numeric_hparams, {})
            except Exception as e:
                print(f"⚠️  TensorBoard hparams 记录失败: {e}")
    
    def log_model_stats(self, model: torch.nn.Module, step: int, model_name: str = "model"):
        """记录模型统计信息"""
        stats = {}
        
        # 参数统计
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        stats[f"{model_name}/total_params"] = total_params
        stats[f"{model_name}/trainable_params"] = trainable_params
        
        # 梯度统计
        if model.training:
            grad_norms = []
            for p in model.parameters():
                if p.grad is not None:
                    grad_norms.append(p.grad.norm().item())
            
            if grad_norms:
                stats[f"{model_name}/grad_norm_mean"] = np.mean(grad_norms)
                stats[f"{model_name}/grad_norm_max"] = np.max(grad_norms)
                stats[f"{model_name}/grad_norm_std"] = np.std(grad_norms)
        
        # 权重统计
        weight_norms = []
        for name, p in model.named_parameters():
            if 'weight' in name:
                weight_norms.append(p.norm().item())
        
        if weight_norms:
            stats[f"{model_name}/weight_norm_mean"] = np.mean(weight_norms)
            stats[f"{model_name}/weight_norm_max"] = np.max(weight_norms)
        
        self.log_metrics(stats, step)
    
    def log_cache_stats(self, cache_stats: Dict[str, Any], step: int):
        """记录缓存统计"""
        cache_metrics = {}
        
        if 'hit_rate' in cache_stats:
            cache_metrics['cache/hit_rate'] = cache_stats['hit_rate']
        if 'hits' in cache_stats:
            cache_metrics['cache/hits'] = cache_stats['hits']
        if 'misses' in cache_stats:
            cache_metrics['cache/misses'] = cache_stats['misses']
        if 'total_entries' in cache_stats:
            cache_metrics['cache/total_entries'] = cache_stats['total_entries']
        
        if cache_metrics:
            self.log_metrics(cache_metrics, step)
    
    def log_reward_decomposition(self, reward_result: Dict[str, float], step: int):
        """记录奖励分解"""
        decomp_metrics = {}
        
        if 'reward' in reward_result:
            decomp_metrics['reward/total'] = reward_result['reward']
        if 'edp_component' in reward_result:
            decomp_metrics['reward/edp_component'] = reward_result['edp_component']
        if 'util_component' in reward_result:
            decomp_metrics['reward/util_component'] = reward_result['util_component']
        if 'energy_component' in reward_result:
            decomp_metrics['reward/energy_component'] = reward_result['energy_component']
        
        self.log_metrics(decomp_metrics, step)
    
    def log_sampling_temperature(self, temperature: float, cfg_scale: float, step: int):
        """记录采样超参数"""
        self.log_metrics({
            'sampling/temperature': temperature,
            'sampling/cfg_scale': cfg_scale
        }, step)
    
    def save_checkpoint(self, 
                       policy: torch.nn.Module,
                       q_network: torch.nn.Module,
                       optimizers: Dict[str, torch.optim.Optimizer],
                       step: int,
                       metrics: Dict[str, float]):
        """保存检查点"""
        checkpoint_dir = os.path.join(self.log_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint = {
            'step': step,
            'policy_state_dict': policy.state_dict(),
            'q_network_state_dict': q_network.state_dict(),
            'optimizers': {name: opt.state_dict() for name, opt in optimizers.items()},
            'metrics': metrics,
            'config': self.config_cache
        }
        
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_step_{step}.pt")
        torch.save(checkpoint, checkpoint_path)
        
        # 保存最佳模型
        if 'avg_reward' in metrics:
            best_path = os.path.join(checkpoint_dir, "best_model.pt")
            if not os.path.exists(best_path) or self._is_better_model(metrics, best_path):
                torch.save(checkpoint, best_path)
                print(f"💾 保存最佳模型: reward={metrics['avg_reward']:.2f}")
    
    def _is_better_model(self, current_metrics: Dict[str, float], best_path: str) -> bool:
        """判断是否为更好的模型"""
        try:
            best_checkpoint = torch.load(best_path, map_location='cpu')
            best_reward = best_checkpoint['metrics'].get('avg_reward', -float('inf'))
            current_reward = current_metrics.get('avg_reward', -float('inf'))
            return current_reward > best_reward
        except:
            return True
    
    def finalize(self):
        """完成日志记录"""
        # 保存本地缓存
        with open(self.local_log_path, 'w') as f:
            json.dump(dict(self.metrics_cache), f, indent=2)
        
        # 关闭 TensorBoard
        if self.tb_writer:
            self.tb_writer.close()
        
        # 完成 W&B
        if self.wandb_run:
            self.wandb_run.finish()
        
        total_time = time.time() - self.start_time
        print(f"📊 实验完成，总耗时: {total_time:.1f}s")
        print(f"📂 日志已保存: {self.local_log_path}")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.finalize()


def create_experiment_logger(experiment_name: str, config: Optional[Dict] = None) -> ExperimentLogger:
    """工厂函数：创建实验日志记录器"""
    return ExperimentLogger(
        experiment_name=experiment_name,
        config=config,
        use_wandb=True,
        use_tensorboard=True,
        wandb_mode="offline"  # 默认离线，避免网络问题
    )


if __name__ == "__main__":
    print("测试实验日志系统...")
    
    # 创建日志记录器
    with create_experiment_logger("test_logging", {"lr": 1e-4, "batch_size": 32}) as logger:
        
        # 记录超参数
        logger.log_hyperparameters({"model": "diffusion", "layers": 4})
        
        # 模拟训练过程
        for step in range(10):
            # 记录训练指标
            metrics = {
                'loss': np.random.uniform(0.5, 2.0),
                'reward': np.random.uniform(-50, 10),
                'accuracy': np.random.uniform(0.3, 0.9)
            }
            logger.log_metrics(metrics, step, prefix="train")
            
            # 记录缓存统计
            cache_stats = {
                'hits': np.random.randint(0, 20),
                'misses': np.random.randint(0, 5),
                'hit_rate': np.random.uniform(0.6, 0.95)
            }
            logger.log_cache_stats(cache_stats, step)
            
            # 记录奖励分解
            reward_decomp = {
                'reward': metrics['reward'],
                'edp_component': np.random.uniform(-30, 5),
                'util_component': np.random.uniform(-20, 5)
            }
            logger.log_reward_decomposition(reward_decomp, step)
            
            # 记录采样参数
            logger.log_sampling_temperature(
                temperature=0.1 + step * 0.01,
                cfg_scale=1.0 + step * 0.05,
                step=step
            )
    
    print("✅ 实验日志系统测试完成！")
