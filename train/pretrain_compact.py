#!/usr/bin/env python3
"""
改进的扩散模型预训练脚本
使用紧凑型backbone和改进的掩码策略
"""
import os
import sys
import torch
import numpy as np
from tqdm import tqdm

# 添加路径
sys.path.append('/root/GRL-tensortuing/GenerativeRL')
sys.path.append('/root/GRL-tensortuing')
sys.path.append('/root/GRL-tensortuing/experiment930')

from models.compact_diffusion import create_compact_diffusion_model
from data.eyeriss_dataloader import create_eyeriss_dataloader
from utils.masking_utils import MaskingStrategy, AdaptiveMasking, apply_masked_loss
from adapters.prime_subset_mapper import PrimeSubsetMapper


class CompactDiffusionTrainer:
    """紧凑型扩散模型训练器"""
    
    def __init__(self, 
                 device: str = "cuda:4",
                 backbone_type: str = 'mlp',  # 使用更轻量的MLP
                 lr: float = 1e-4,
                 batch_size: int = 16):
        
        self.device = device
        self.backbone_type = backbone_type
        self.lr = lr
        self.batch_size = batch_size
        
        print(f"[CompactTrainer] 设备: {device}, Backbone: {backbone_type}")
        
        # 创建紧凑型模型
        self.model = create_compact_diffusion_model(backbone_type, device)
        
        # 掩码策略
        # 动态确定action_dim
        self.masking_strategy = MaskingStrategy(action_dim=336)  # 固定为336
        self.adaptive_masking = AdaptiveMasking(self.masking_strategy)
        
        # 素因子映射器
        tc_root = "/root/Soter_v4/Soter_v4/Soter/TensorComputations"
        self.prime_mapper = PrimeSubsetMapper(tc_root)
        
        # 优化器
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        
        # 统计参数数量
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"[CompactTrainer] 模型参数: {total_params:,}")
    
    def train_epoch(self, dataloader, epoch: int, max_epochs: int) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}")):
            self.optimizer.zero_grad()
            
            states = batch['state'].to(self.device)
            actions = batch['action'].to(self.device)
            B = actions.shape[0]
            
            # 创建课程学习掩码
            mask = self.adaptive_masking.get_training_mask(B, epoch, max_epochs, self.device)
            
            # 调试信息：打印张量形状
            if batch_idx == 0:  # 只在第一个batch打印
                print(f"[DEBUG] Batch {batch_idx}: 开始处理")
                print(f"[DEBUG] actions.shape: {actions.shape}")
                print(f"[DEBUG] states.shape: {states.shape}")
                print(f"[DEBUG] mask.shape: {mask.shape}")
                print(f"[DEBUG] mask.dtype: {mask.dtype}")
                print(f"[DEBUG] 设备: {actions.device}")
            
            # 实现自定义的掩码score matching损失
            try:
                # 生成随机时间步和噪声
                t = torch.rand(B, device=self.device)  # (B,) 一维时间步
                noise = torch.randn_like(actions)
                
                # 调试信息：打印时间步和噪声形状
                if batch_idx == 0:
                    print(f"[DEBUG] t.shape: {t.shape}")
                    print(f"[DEBUG] noise.shape: {noise.shape}")
                
                # 扩散过程：添加噪声
                sf = self.model.score_function_
                process = sf.process
                std = process.std(t, actions)
                scale = process.scale(t, actions)
                x_t = scale * actions + std * noise
                
                if batch_idx == 0:
                    print(f"[DEBUG] x_t.shape: {x_t.shape}")
                    print(f"[DEBUG] std.shape: {std.shape}")
                    print(f"[DEBUG] scale.shape: {scale.shape}")
                
                # 手动处理输入编码和连接
                print(f"[DEBUG] 手动处理输入编码")
                
                # 手动调用编码器
                # 问题：t_encoder是Identity而不是GaussianFourierProjectionTimeEncoder
                # 解决方案：手动将t扩展为2维张量
                print(f"[DEBUG] t_encoder类型: {type(self.model.model.model['t_encoder'])}")
                print(f"[DEBUG] t输入形状: {t.shape}")
                
                # 由于t_encoder是Identity，我们手动扩展t的维度，并确保在正确设备上
                t_encoded = t.unsqueeze(-1).expand(-1, 32).to(self.device)  # (B,) -> (B, 32)
                print(f"[DEBUG] t_encoded修正后形状: {t_encoded.shape}")
                
                x_encoded = x_t.to(self.device)  # 确保在cuda:4上 (B, 336)
                condition_encoded = states.to(self.device)  # 确保在cuda:4上 (B, 252)
                
                if batch_idx == 0:
                    print(f"[DEBUG] t_encoded.shape: {t_encoded.shape}")
                    print(f"[DEBUG] x_encoded.shape: {x_encoded.shape}")
                    print(f"[DEBUG] condition_encoded.shape: {condition_encoded.shape}")
                
                # 直接调用backbone（ConcatenateMLP）
                pred_noise = self.model.model.model["backbone"](t_encoded, x_encoded, condition_encoded)
                
                if batch_idx == 0:
                    print(f"[DEBUG] pred_noise.shape: {pred_noise.shape}")
                
                # 确保噪声也在正确设备上，然后应用掩码损失
                noise = noise.to(self.device)
                loss = apply_masked_loss(torch.nn.MSELoss(), pred_noise, noise, mask)
                
            except Exception as e:
                print(f"[警告] Batch {batch_idx} 失败: {e}")
                if batch_idx == 0:  # 只在第一个batch打印详细错误
                    import traceback
                    traceback.print_exc()
                continue
            
            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if batch_idx % 5 == 0:
                k = self.masking_strategy.apply_progressive_k_schedule(epoch, max_epochs)
                print(f"  Batch {batch_idx}: loss={loss.item():.6f}, k={k}")
        
        return total_loss / max(num_batches, 1)
    
    def train(self, data_path: str, num_epochs: int = 10, save_dir: str = None):
        """训练主循环"""
        if save_dir is None:
            save_dir = "/root/GRL-tensortuing/experiment930/checkpoints/compact"
        os.makedirs(save_dir, exist_ok=True)
        
        # 加载数据
        dataloader = create_eyeriss_dataloader(
            npz_path=data_path,
            batch_size=self.batch_size,
            shuffle=True
        )
        
        print(f"训练数据: {len(dataloader.dataset)} samples, {len(dataloader)} batches")
        
        best_loss = float('inf')
        
        for epoch in range(num_epochs):
            print(f"\n--- Epoch {epoch+1}/{num_epochs} ---")
            
            # 训练
            train_loss = self.train_epoch(dataloader, epoch, num_epochs)
            print(f"Epoch {epoch+1}: avg_loss = {train_loss:.6f}")
            
            # 保存检查点
            if train_loss < best_loss:
                best_loss = train_loss
                best_path = os.path.join(save_dir, f"best_{self.backbone_type}_diffusion.pth")
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'epoch': epoch,
                    'loss': train_loss,
                    'backbone_type': self.backbone_type
                }, best_path)
                print(f"保存最佳模型: {best_path}")
            
            # 定期保存
            if (epoch + 1) % 5 == 0:
                epoch_path = os.path.join(save_dir, f"{self.backbone_type}_epoch_{epoch+1}.pth")
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'epoch': epoch,
                    'loss': train_loss,
                    'backbone_type': self.backbone_type
                }, epoch_path)
                print(f"保存检查点: {epoch_path}")
        
        print(f"\n训练完成! 最佳损失: {best_loss:.6f}")
        return best_loss


def main():
    print("=" * 60)
    print("🚀 紧凑型扩散模型预训练")
    print("=" * 60)
    
    # 参数配置
    device = "cuda:4"
    backbone_type = os.getenv('BACKBONE_TYPE', 'mlp')  # 默认使用更轻量的MLP
    num_epochs = int(os.getenv('NUM_EPOCHS', '8'))
    batch_size = int(os.getenv('BATCH_SIZE', '16'))
    lr = float(os.getenv('LEARNING_RATE', '1e-4'))
    
    data_path = "/root/GRL-tensortuing/experiment930/offline_data/soter_extracted_data.npz"
    save_dir = "/root/GRL-tensortuing/experiment930/checkpoints/compact"
    
    print(f"Backbone类型: {backbone_type}")
    print(f"训练轮数: {num_epochs}")
    print(f"批次大小: {batch_size}")
    print(f"学习率: {lr}")
    
    # 创建训练器
    trainer = CompactDiffusionTrainer(
        device=device,
        backbone_type=backbone_type,
        lr=lr,
        batch_size=batch_size
    )
    
    # 开始训练
    best_loss = trainer.train(data_path, num_epochs, save_dir)
    
    print("=" * 60)
    print(f"🎉 预训练完成! 最佳损失: {best_loss:.6f}")
    print(f"模型已保存到: {save_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
