from typing import Dict


def compute_reward(metrics: Dict[str, float], mode: str = "edp", alpha: float = 1.0, beta: float = 1.0, gamma: float = 0.0) -> float:
    latency = float(metrics.get("latency", 0.0))
    energy = float(metrics.get("energy", 0.0))
    area = float(metrics.get("area", 0.0))

    if mode == "edp":
        edp = latency * energy
        # 负号使得最小化EDP => 最大化reward
        reward = -_safe_normalize(edp)
        return reward
    elif mode == "weighted_sum":
        value = alpha * latency + beta * energy + gamma * area
        return -_safe_normalize(value)
    else:
        raise ValueError(f"Unknown reward mode: {mode}")


def _safe_normalize(x: float) -> float:
    # 简单对数缩放 + 钳制，降低尺度差异的影响
    import math

    x = max(x, 1e-12)
    v = math.log10(x)
    # 将数值压到大致[-10, 10]范围
    return max(min(v, 10.0), -10.0) 