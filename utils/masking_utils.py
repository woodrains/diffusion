"""
掩码和截断工具函数
实现方案B的动态掩码逻辑和素因子截断策略
"""
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional


class MaskingStrategy:
    """掩码策略管理器"""
    
    def __init__(self, action_dim: int = 336, target_primes: int = 7):
        """
        Args:
            action_dim: 动作维度 (21*16=336)
            target_primes: 目标素因子数量
        """
        self.action_dim = action_dim
        self.target_primes = target_primes
        self.num_levels = 21  # buffer levels * steps
        self.dims_per_level = 16  # order(1) + tiles(7) + parallel(1) + sp_tiles(7)
    
    def create_curriculum_mask(self, batch_size: int, k: Optional[int] = None, 
                              device: str = 'cpu') -> torch.Tensor:
        """
        创建课程学习掩码
        
        Args:
            batch_size: 批次大小
            k: 素因子维度数量，None表示随机采样
            device: 设备
            
        Returns:
            mask: (B, 336) 掩码张量
        """
        if k is None:
            k = np.random.randint(1, self.target_primes + 1)
        
        mask = torch.zeros(batch_size, self.action_dim, device=device)
        mask_reshaped = mask.view(batch_size, self.num_levels, self.dims_per_level)
        
        # 始终保留 order(0) 和 parallel(8) 维度
        mask_reshaped[:, :, 0] = 1.0  # order
        mask_reshaped[:, :, 8] = 1.0  # parallel
        
        # 随机选择k个素因子维度
        for b in range(batch_size):
            chosen_primes = np.random.choice(self.target_primes, size=k, replace=False)
            for prime_idx in chosen_primes:
                mask_reshaped[b, :, 1 + prime_idx] = 1.0      # tile
                mask_reshaped[b, :, 9 + prime_idx] = 1.0      # sp_tile
        
        return mask.view(batch_size, self.action_dim)
    
    def create_layer_specific_mask(self, batch_size: int, layer_name: str, 
                                  prime_mapper, device: str = 'cpu') -> torch.Tensor:
        """
        创建层特定的掩码（基于PrimeSubsetMapper）
        
        Args:
            batch_size: 批次大小
            layer_name: 层名称
            prime_mapper: PrimeSubsetMapper实例
            device: 设备
            
        Returns:
            mask: (B, 336) 掩码张量
        """
        mask = torch.zeros(batch_size, self.action_dim, device=device)
        mask_reshaped = mask.view(batch_size, self.num_levels, self.dims_per_level)
        
        # 始终保留 order 和 parallel
        mask_reshaped[:, :, 0] = 1.0
        mask_reshaped[:, :, 8] = 1.0
        
        # 获取层的有效素因子掩码
        mapping = prime_mapper.map_layer_to_global(layer_name)
        valid_mask = mapping['valid_mask']
        
        # 应用层特定掩码
        for prime_idx in range(self.target_primes):
            if valid_mask[prime_idx]:
                mask_reshaped[:, :, 1 + prime_idx] = 1.0  # tile
                mask_reshaped[:, :, 9 + prime_idx] = 1.0  # sp_tile
        
        return mask.view(batch_size, self.action_dim)
    
    def apply_progressive_k_schedule(self, epoch: int, max_epochs: int) -> int:
        """
        渐进式k调度：训练初期使用较小k，后期使用较大k
        
        Args:
            epoch: 当前epoch
            max_epochs: 总epoch数
            
        Returns:
            k: 当前应使用的素因子数量
        """
        # 线性增长：从k=1到k=7
        progress = epoch / max(max_epochs - 1, 1)
        k = max(1, min(self.target_primes, int(1 + progress * (self.target_primes - 1))))
        return k
    
    def truncate_by_contribution(self, action: np.ndarray, layer_name: str, 
                                prime_mapper, max_primes: int = 7) -> np.ndarray:
        """
        按贡献度截断素因子（超过max_primes的部分）
        
        Args:
            action: (21, 16) 动作数组
            layer_name: 层名称
            prime_mapper: PrimeSubsetMapper实例
            max_primes: 最大保留素因子数
            
        Returns:
            truncated_action: 截断后的动作
        """
        action_copy = action.copy()
        
        # 计算每个素因子维度的总贡献（tile + sp_tile的指数和）
        prime_contributions = []
        for i in range(self.target_primes):
            tile_contrib = np.sum(np.abs(action_copy[:, 1 + i]))      # tile维度
            sp_tile_contrib = np.sum(np.abs(action_copy[:, 9 + i]))   # sp_tile维度
            total_contrib = tile_contrib + sp_tile_contrib
            prime_contributions.append((i, total_contrib))
        
        # 按贡献度排序，保留top-K
        prime_contributions.sort(key=lambda x: x[1], reverse=True)
        keep_indices = [idx for idx, _ in prime_contributions[:max_primes]]
        
        # 截断低贡献维度
        for i in range(self.target_primes):
            if i not in keep_indices:
                action_copy[:, 1 + i] = 0  # 清零tile维度
                action_copy[:, 9 + i] = 0  # 清零sp_tile维度
        
        return action_copy


class AdaptiveMasking:
    """自适应掩码管理"""
    
    def __init__(self, masking_strategy: MaskingStrategy):
        self.strategy = masking_strategy
        self.training_phase = 0  # 0: 预训练, 1: 强化学习
        
    def get_training_mask(self, batch_size: int, epoch: int = 0, max_epochs: int = 100,
                         device: str = 'cpu') -> torch.Tensor:
        """获取训练时的掩码"""
        if self.training_phase == 0:
            # 预训练：课程学习
            k = self.strategy.apply_progressive_k_schedule(epoch, max_epochs)
            return self.strategy.create_curriculum_mask(batch_size, k, device)
        else:
            # 强化学习：随机k
            return self.strategy.create_curriculum_mask(batch_size, None, device)
    
    def get_inference_mask(self, batch_size: int, layer_name: str, 
                          prime_mapper, device: str = 'cpu') -> torch.Tensor:
        """获取推理时的层特定掩码"""
        return self.strategy.create_layer_specific_mask(
            batch_size, layer_name, prime_mapper, device
        )
    
    def set_training_phase(self, phase: int):
        """设置训练阶段"""
        self.training_phase = phase
        print(f"[AdaptiveMasking] 切换到训练阶段 {phase}")


def apply_masked_loss(loss_fn, pred: torch.Tensor, target: torch.Tensor, 
                     mask: torch.Tensor) -> torch.Tensor:
    """
    应用掩码的损失计算
    
    Args:
        loss_fn: 损失函数
        pred: 预测值 (B, action_dim)
        target: 目标值 (B, action_dim)
        mask: 掩码 (B, action_dim)
        
    Returns:
        masked_loss: 掩码损失
    """
    # 计算逐元素损失
    if hasattr(loss_fn, 'reduction'):
        original_reduction = loss_fn.reduction
        loss_fn.reduction = 'none'
        element_loss = loss_fn(pred, target)
        loss_fn.reduction = original_reduction
    else:
        element_loss = (pred - target) ** 2  # MSE fallback
    
    # 应用掩码
    masked_loss = element_loss * mask
    
    # 归一化：只在有效元素上计算平均值
    valid_elements = mask.sum()
    if valid_elements > 0:
        return masked_loss.sum() / valid_elements
    else:
        return torch.tensor(0.0, device=pred.device)


if __name__ == "__main__":
    print("测试掩码工具...")
    
    # 创建掩码策略
    strategy = MaskingStrategy()
    adaptive = AdaptiveMasking(strategy)
    
    # 测试课程学习掩码
    print("\n1. 测试课程学习掩码:")
    for epoch in [0, 5, 9]:
        k = strategy.apply_progressive_k_schedule(epoch, 10)
        mask = strategy.create_curriculum_mask(2, k, 'cpu')
        active_dims = mask.sum().item()
        print(f"   Epoch {epoch}: k={k}, 激活维度={active_dims}")
    
    # 测试掩码损失
    print("\n2. 测试掩码损失:")
    pred = torch.randn(2, 336)
    target = torch.randn(2, 336)
    mask = strategy.create_curriculum_mask(2, 3, 'cpu')
    
    loss_fn = torch.nn.MSELoss()
    normal_loss = loss_fn(pred, target)
    masked_loss = apply_masked_loss(loss_fn, pred, target, mask)
    
    print(f"   正常损失: {normal_loss:.6f}")
    print(f"   掩码损失: {masked_loss:.6f}")
    print(f"   掩码比例: {mask.mean().item():.3f}")
    
    print("\n✅ 掩码工具测试完成！")
