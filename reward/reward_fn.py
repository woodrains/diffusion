from typing import Dict, Optional, Tuple
import numpy as np
import math


class EnhancedRewardFunction:
    """增强的奖励函数，支持多目标、归一化和基线跟踪"""
    
    def __init__(
        self,
        mode: str = "multi_objective",  # 默认绑定 Utilization 与 Energy
        normalization: str = "moving_baseline",  # 训练更稳定的归一化
        weights: Dict[str, float] = None,
        baseline_window: int = 100
    ):
        self.mode = mode
        self.normalization = normalization
        self.weights = weights or {"edp": 0.0, "utilization": 2.0, "energy": -2.5}
        
        # 用于归一化的历史统计
        self.baseline_window = baseline_window
        self.history = {
            "cycles": [],
            "energy": [], 
            "edp": [],
            "utilization": [],
            "energy_per_compute": []
        }
        
    def compute_reward(self, metrics: Dict[str, float], is_valid: bool = True) -> Dict[str, float]:
        """
        计算增强奖励
        
        Args:
            metrics: Timeloop输出的指标字典
            is_valid: 映射是否合法
            
        Returns:
            包含reward和分解指标的字典
        """
        # 非法映射直接惩罚
        if not is_valid:
            return {
                "reward": -1000.0,
                "raw_reward": -1000.0,
                "penalty": -1000.0,
                "edp_component": 0.0,
                "util_component": 0.0,
                "energy_component": 0.0
            }
        
        # 提取基础指标
        cycles = float(metrics.get("cycles", 0.0))
        energy = float(metrics.get("energy", 0.0)) 
        edp = float(metrics.get("edp", cycles * energy))
        utilization = float(metrics.get("utilization", 0.0))
        energy_per_compute = float(metrics.get("energy_per_compute", energy))
        
        # 更新历史统计
        self._update_history(cycles, energy, edp, utilization, energy_per_compute)
        
        # 归一化指标
        norm_edp = self._normalize_metric(edp, "edp")
        norm_util = self._normalize_metric(utilization, "utilization") 
        norm_energy = self._normalize_metric(energy_per_compute, "energy_per_compute")
        
        # 计算分量
        edp_component = self.weights.get("edp", -1.0) * norm_edp
        util_component = self.weights.get("utilization", 100.0) * norm_util
        energy_component = self.weights.get("energy", -0.1) * norm_energy
        
        # P1增强：添加低Utilization惩罚
        util_penalty = 0.0
        if utilization < 0.9:  # 低于90%的Util施加惩罚
            util_penalty = -2.0 * (0.9 - utilization)  # 线性惩罚，最大-1.8
        
        # 多目标组合
        if self.mode == "edp":
            raw_reward = edp_component
        elif self.mode == "edp_util":
            raw_reward = edp_component + util_component
        elif self.mode == "multi_objective":
            raw_reward = edp_component + util_component + energy_component + util_penalty
        else:
            raise ValueError(f"Unknown reward mode: {self.mode}")
        
        return {
            "reward": float(raw_reward),
            "raw_reward": float(raw_reward),
            "penalty": float(util_penalty),
            "edp_component": float(edp_component),
            "util_component": float(util_component),
            "energy_component": float(energy_component),
            "util_penalty": float(util_penalty),
            "norm_edp": float(norm_edp),
            "norm_util": float(norm_util),
            "norm_energy": float(norm_energy)
        }
    
    def _update_history(self, cycles: float, energy: float, edp: float, 
                       utilization: float, energy_per_compute: float):
        """更新历史统计"""
        self.history["cycles"].append(cycles)
        self.history["energy"].append(energy)
        self.history["edp"].append(edp)
        self.history["utilization"].append(utilization) 
        self.history["energy_per_compute"].append(energy_per_compute)
        
        # 限制历史长度
        for key in self.history:
            if len(self.history[key]) > self.baseline_window:
                self.history[key] = self.history[key][-self.baseline_window:]
    
    def _normalize_metric(self, value: float, metric_name: str) -> float:
        """归一化单个指标"""
        if value <= 0:
            return 0.0
        
        # 🔥 关键修复：utilization使用线性归一化，其他指标使用log_scale
        if metric_name == "utilization":
            # Utilization是[0,1]范围的比例，直接使用，不需要log变换
            return min(1.0, max(0.0, value))
        
        if self.normalization == "log_scale":
            return self._log_normalize(value)
        elif self.normalization == "z_score":
            return self._z_score_normalize(value, metric_name)
        elif self.normalization == "percentile":
            return self._percentile_normalize(value, metric_name)
        elif self.normalization == "moving_baseline":
            return self._moving_baseline_normalize(value, metric_name)
        else:
            return value  # 无归一化
    
    def _log_normalize(self, x: float) -> float:
        """对数缩放归一化"""
        x = max(x, 1e-12)
        v = math.log10(x)
        return max(min(v, 10.0), -10.0)
    
    def _z_score_normalize(self, value: float, metric_name: str) -> float:
        """Z-score归一化"""
        history = self.history.get(metric_name, [])
        if len(history) < 2:
            return self._log_normalize(value)
        
        mean_val = np.mean(history)
        std_val = np.std(history) + 1e-8
        
        return (value - mean_val) / std_val
    
    def _percentile_normalize(self, value: float, metric_name: str) -> float:
        """分位数归一化"""
        history = self.history.get(metric_name, [])
        if len(history) < 5:
            return self._log_normalize(value)
        
        # 使用历史数据的25%和75%分位数
        q25 = np.percentile(history, 25)
        q75 = np.percentile(history, 75)
        iqr = q75 - q25 + 1e-8
        
        return (value - q25) / iqr
    
    def _moving_baseline_normalize(self, value: float, metric_name: str) -> float:
        """移动基线归一化"""
        history = self.history.get(metric_name, [])
        if len(history) < 5:
            return self._log_normalize(value)
        
        # 使用最近N个样本的指数移动平均作为基线
        weights = np.exp(-np.arange(len(history)) * 0.1)  # 指数衰减权重
        weights = weights[::-1]  # 翻转，使最新的权重最大
        weights = weights / weights.sum()
        
        baseline = np.average(history, weights=weights)
        
        return (value - baseline) / max(baseline, 1e-8)


# 全局实例
_global_reward_fn: Optional[EnhancedRewardFunction] = None


def get_reward_function(
    mode: str = "multi_objective",
    normalization: str = "moving_baseline",
    weights: Dict[str, float] = None
) -> EnhancedRewardFunction:
    """获取全局奖励函数实例"""
    global _global_reward_fn
    if _global_reward_fn is None:
        _global_reward_fn = EnhancedRewardFunction(mode, normalization, weights)
    return _global_reward_fn


def compute_reward(metrics: Dict[str, float], is_valid: bool = True, 
                  mode: str = "edp_util", **kwargs) -> float:
    """
    兼容的奖励计算接口
    
    Args:
        metrics: Timeloop指标字典
        is_valid: 映射是否合法
        mode: 奖励模式
        
    Returns:
        标量奖励值
    """
    reward_fn = get_reward_function(mode=mode, **kwargs)
    result = reward_fn.compute_reward(metrics, is_valid)
    return result["reward"]


# 向后兼容
def _safe_normalize(x: float) -> float:
    """向后兼容的归一化函数"""
    x = max(x, 1e-12)
    v = math.log10(x)
    return max(min(v, 10.0), -10.0)


if __name__ == "__main__":
    # 测试用例
    print("=== Enhanced Reward Function 测试 ===")
    
    # 创建测试指标
    test_metrics = {
        "cycles": 1000.0,
        "energy": 50000.0,
        "edp": 50000000.0,
        "utilization": 0.75,
        "energy_per_compute": 2.5
    }
    
    # 测试不同模式
    modes = ["edp", "edp_util", "multi_objective"]
    normalizations = ["log_scale", "z_score", "moving_baseline"]
    
    for mode in modes:
        for norm in normalizations:
            reward_fn = EnhancedRewardFunction(mode=mode, normalization=norm)
            
            # 累积几个样本建立基线
            for _ in range(10):
                result = reward_fn.compute_reward(test_metrics)
            
            print(f"{mode} + {norm}: {result['reward']:.3f}")
            print(f"  分解: EDP={result['edp_component']:.3f}, Util={result['util_component']:.3f}")
    
    print("✅ Enhanced Reward Function 测试完成") 