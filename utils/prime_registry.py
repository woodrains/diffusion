"""
Prime Registry - 统一的素因子映射模块
确保在输入构造、策略离散化、输出适配三处共享一致的 prime2idx 映射
"""

from typing import List, Dict, Optional
import numpy as np


class PrimeRegistry:
    """统一的素因子注册表"""
    
    # Eyeriss 标准素因子库（与Soter保持一致）
    DEFAULT_PRIMES = [2, 3, 4, 5, 7, 8, 9, 11, 13, 16]  # 扩展到top-10
    
    # 维度名称映射
    DIM_NAMES = ['R', 'S', 'P', 'Q', 'N', 'K', 'C']
    
    def __init__(self, primes: Optional[List[int]] = None):
        self.primes = primes or self.DEFAULT_PRIMES.copy()
        self.prime2idx = {prime: idx for idx, prime in enumerate(self.primes)}
        self.idx2prime = {idx: prime for idx, prime in enumerate(self.primes)}
        
    def get_prime2idx(self) -> Dict[int, int]:
        """获取素因子到索引的映射"""
        return self.prime2idx.copy()
    
    def get_idx2prime(self) -> Dict[int, int]:
        """获取索引到素因子的映射"""
        return self.idx2prime.copy()
    
    def get_primes(self) -> List[int]:
        """获取所有素因子"""
        return self.primes.copy()
    
    def get_max_prime_slots(self) -> int:
        """获取最大素因子槽位数"""
        return len(self.primes)
    
    def expand_to_slots(self, factors: Dict[int, int], max_slots: int = 7) -> np.ndarray:
        """
        将因子字典扩展到固定槽位数组
        
        Args:
            factors: {prime: count} 因子映射
            max_slots: 目标槽位数（默认7，与Soter保持一致）
            
        Returns:
            长度为 max_slots 的数组，未使用槽位为0
        """
        slots = np.zeros(max_slots, dtype=np.int32)
        
        for prime, count in factors.items():
            if prime in self.prime2idx:
                idx = self.prime2idx[prime]
                if idx < max_slots:
                    slots[idx] = count
        
        return slots
    
    def merge_overflow_primes(self, factors: Dict[int, int], max_slots: int = 7) -> Dict[int, int]:
        """
        处理超出槽位的素因子：合并策略
        
        Args:
            factors: 原始因子字典
            max_slots: 最大可用槽位
            
        Returns:
            合并后的因子字典，确保不超过 max_slots
        """
        merged = {}
        overflow_product = 1
        
        # 按素因子大小排序，优先保留小素因子
        sorted_primes = sorted(factors.keys())
        
        for prime in sorted_primes:
            count = factors[prime]
            if prime in self.prime2idx and self.prime2idx[prime] < max_slots:
                merged[prime] = count
            else:
                # 超出槽位的素因子累积到乘积中
                overflow_product *= (prime ** count)
        
        # 将溢出乘积分解到可用的槽位中
        if overflow_product > 1:
            # 优先使用较大的可用素因子分解
            available_primes = [p for p in self.primes if p not in merged and self.prime2idx[p] < max_slots]
            available_primes.sort(reverse=True)  # 降序
            
            for prime in available_primes:
                if overflow_product <= 1:
                    break
                    
                count = 0
                while overflow_product % prime == 0:
                    overflow_product //= prime
                    count += 1
                
                if count > 0:
                    merged[prime] = merged.get(prime, 0) + count
            
            # 如果还有剩余，合并到最大可用素因子
            if overflow_product > 1 and available_primes:
                largest_prime = available_primes[0]
                # 近似处理：将剩余乘积作为额外的count
                extra_count = max(1, int(np.log2(overflow_product)))
                merged[largest_prime] = merged.get(largest_prime, 0) + extra_count
        
        return merged
    
    def factorize_dimension_value(self, value: int, max_slots: int = 7) -> Dict[int, int]:
        """
        将维度值分解为素因子，限制在可用素因子库内
        
        Args:
            value: 要分解的值
            max_slots: 最大槽位数
            
        Returns:
            因子字典 {prime: count}
        """
        if value <= 1:
            return {}
        
        factors = {}
        remaining = value
        
        # 按素因子大小顺序分解（优先使用小素因子）
        for prime in sorted(self.primes):
            if remaining <= 1:
                break
                
            count = 0
            while remaining % prime == 0:
                remaining //= prime
                count += 1
            
            if count > 0:
                factors[prime] = count
        
        # 如果有剩余（质数或超出素因子库的合数），近似处理
        if remaining > 1:
            # 找最接近的素因子
            closest_prime = min(self.primes, key=lambda p: abs(p - remaining))
            factors[closest_prime] = factors.get(closest_prime, 0) + 1
        
        # 合并溢出
        return self.merge_overflow_primes(factors, max_slots)
    
    def clip_and_repair_factors(
        self, 
        action_values: np.ndarray, 
        constraint_value: int,
        max_slots: int = 7
    ) -> np.ndarray:
        """
        Clip动作值并修复为合法因子配置
        
        Args:
            action_values: 原始动作值 (max_slots,)
            constraint_value: 约束值（如problem中的R,S,P等）
            max_slots: 槽位数
            
        Returns:
            修复后的因子配置 (max_slots,)
        """
        # 限制在合理范围内
        clipped = np.clip(action_values, 0, 30).astype(int)
        
        # 构造因子字典
        factors = {}
        for i, count in enumerate(clipped[:max_slots]):
            if i < len(self.primes) and count > 0:
                prime = self.primes[i]
                factors[prime] = count
        
        # 计算当前乘积
        current_product = 1
        for prime, count in factors.items():
            current_product *= (prime ** count)
        
        # 如果超过约束，按比例缩减
        if current_product > constraint_value:
            scale_factor = np.log(constraint_value) / max(np.log(current_product), 1e-6)
            
            scaled_factors = {}
            for prime, count in factors.items():
                scaled_count = max(0, int(count * scale_factor))
                if scaled_count > 0:
                    scaled_factors[prime] = scaled_count
            factors = scaled_factors
        
        # 转换回槽位数组
        return self.expand_to_slots(factors, max_slots)


# 全局单例
_global_registry: Optional[PrimeRegistry] = None


def get_prime_registry() -> PrimeRegistry:
    """获取全局素因子注册表单例"""
    global _global_registry
    if _global_registry is None:
        _global_registry = PrimeRegistry()
    return _global_registry


def set_prime_registry(primes: List[int]) -> None:
    """设置全局素因子注册表"""
    global _global_registry
    _global_registry = PrimeRegistry(primes)


if __name__ == "__main__":
    # 测试用例
    registry = get_prime_registry()
    
    print("=== Prime Registry 测试 ===")
    print(f"素因子: {registry.get_primes()}")
    print(f"prime2idx: {registry.get_prime2idx()}")
    
    # 测试因子分解
    test_value = 240  # P维度的典型值
    factors = registry.factorize_dimension_value(test_value)
    print(f"分解 {test_value}: {factors}")
    
    # 测试槽位扩展
    slots = registry.expand_to_slots(factors)
    print(f"槽位扩展: {slots}")
    
    # 测试clip和修复
    action_values = np.array([2, 1, 3, 0, 1, 2, 1])  # 模拟动作输出
    repaired = registry.clip_and_repair_factors(action_values, test_value)
    print(f"修复结果: {repaired}")
    
    print("✅ Prime Registry 测试完成")
