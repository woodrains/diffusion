import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# 添加GenerativeRL路径
sys.path.append('/root/GRL-tensortuing/GenerativeRL')
from grl.generative_models.diffusion_model.diffusion_model import DiffusionModel
from grl.neural_network.residual_network import MLPResNet
from grl.utils.config import EasyDict


class DiffusionPretrainer:
    """Diffusion模型预训练器"""
    
    def __init__(self, device: str = "cuda:4"):
        self.device = device
        
        # 模型配置 - 根据实际数据调整
        self.x_shape = [252]  # 实际state维度
        # 动作扁平化维度与离线数据一致（actions为[N, 42, 8] => 336）
        self.output_dim = 336
        
        # 创建模型
        self.diffusion_model = self._create_diffusion_model()
        
        # 训练参数（可通过环境变量覆盖）
        import os
        self.lr = float(os.getenv('EX930_PRETRAIN_LR', '1e-4'))
        self.num_epochs = int(os.getenv('EX930_PRETRAIN_EPOCHS', '10'))
        self.batch_size = int(os.getenv('EX930_PRETRAIN_BATCH', '64'))
        
        # 优化器
        self.optimizer = torch.optim.AdamW(
            self.diffusion_model.parameters(), 
            lr=self.lr,
            weight_decay=1e-4
        )
        
        # 损失函数
        self.criterion = nn.MSELoss()

    def _score_matching_loss_masked(self, x: torch.Tensor, condition: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """基于库内部实现，增加按元素mask的score matching损失（noise_function路径）。"""
        dm = self.diffusion_model
        sf = dm.score_function_
        process = sf.process
        batch_size = x.shape[0]
        device = x.device
        t_random = torch.rand(batch_size, device=device)
        noise = dm.gaussian_generator(batch_size) if hasattr(dm, 'gaussian_generator') and dm.gaussian_generator is not None else torch.randn_like(x, device=device)
        std = process.std(t_random, x)
        scale = process.scale(t_random, x)
        x_t = scale * x + std * noise
        noise_value = dm.model(t_random, x_t, condition=condition)
        # 应用mask并计算加权MSE
        diff = (noise_value - noise) * mask
        loss = 0.5 * (diff * diff).sum(dim=1).mean(dim=0)
        return loss
        
    def _create_diffusion_model(self) -> DiffusionModel:
        """创建Diffusion模型"""
        
        # 创建DiffusionModel的完整配置
        diffusion_config = EasyDict({
            'device': self.device,
            'x_size': 336,  # 与actions_flat对齐
            'alpha': 1.0,
            'solver': EasyDict({
                'type': 'DPMSolver',
                'args': EasyDict({
                    'order': 2,
                    'device': self.device,
                    'steps': 17,
                })
            }),
            'path': EasyDict({
                'type': 'linear_vp_sde',
                'beta_0': 0.1,
                'beta_1': 20.0,
            }),
            'reverse_path': EasyDict({
                'type': 'linear_vp_sde',
                'beta_0': 0.1,
                'beta_1': 20.0,
            }),
            'model': EasyDict({
                'type': 'noise_function',
                'args': EasyDict({
                    't_encoder': EasyDict({
                        'type': 'GaussianFourierProjectionTimeEncoder',
                        'args': EasyDict(
                            embed_dim=32,
                            scale=30.0,
                        ),
                    }),
                    'backbone': EasyDict({
                        'type': 'ConcatenateMLP',  # 使用支持的模块类型
                        'args': EasyDict({
                            # 第一层输入维度：t(32) + condition(252) + x(336) = 620
                            'hidden_sizes': [620, 512, 512, 336],
                            'output_size': 336,
                            'activation': 'relu',
                        }),
                    }),
                }),
            }),
        })
        
        diffusion_model = DiffusionModel(diffusion_config)
        diffusion_model.to(self.device)
        
        return diffusion_model
    
    def load_offline_data(self, data_path: str) -> DataLoader:
        """加载离线数据"""
        print(f"加载离线数据: {data_path}")
        
        # 使用专用数据加载器
        from data.eyeriss_dataloader import create_eyeriss_dataloader
        
        dataloader = create_eyeriss_dataloader(
            npz_path=data_path,
            batch_size=self.batch_size,
            shuffle=True,
            action_dim=self.output_dim,
            state_dim=self.x_shape[0]
        )
        
        return dataloader
    
    def train_epoch(self, dataloader: DataLoader) -> float:
        """训练一个epoch"""
        self.diffusion_model.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Training")):
            self.optimizer.zero_grad()
            
            states = batch['state'].to(self.device)
            actions = batch['action'].to(self.device)
            
            # 前向传播 - 使用带mask的score matching损失（方案B的掩码训练入口）
            # 采样 k∈[1,7]，仅在选中的tile/sp_tile维度计算损失；order(0)与parallel(8)始终保留
            B = actions.shape[0]
            mask = torch.zeros_like(actions, device=self.device)
            actions_reshaped = actions.view(B, 21, 16)
            mask_reshaped = mask.view(B, 21, 16)
            # 始终保留 order 与 parallel 位
            mask_reshaped[:, :, 0] = 1.0
            mask_reshaped[:, :, 8] = 1.0
            # 采样k个素因子子维度
            import random
            k = random.randint(1, 7)
            chosen = sorted(random.sample(range(7), k))
            for idx in chosen:
                mask_reshaped[:, :, 1 + idx] = 1.0           # tile
                mask_reshaped[:, :, 9 + idx] = 1.0           # sp_tile
            mask = mask_reshaped.view(B, -1)
            loss = self._score_matching_loss_masked(
                x=actions,
                condition=states,
                mask=mask,
            )
            
            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.diffusion_model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 1 == 0:  # 每个batch都打印，因为数据量小
                print(f"  Batch {batch_idx}: loss = {loss.item():.6f}")
        
        return total_loss / len(dataloader)
    
    def validate(self, dataloader: DataLoader) -> float:
        """验证模型"""
        self.diffusion_model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for states, actions in tqdm(dataloader, desc="Validation"):
                loss = self.diffusion_model.score_matching_loss(
                    x=actions,
                    condition=states,
                    weighting_scheme="vanilla",
                    average=True
                )
                total_loss += loss.item()
        
        return total_loss / len(dataloader)
    
    def train(self, data_path: str, save_dir: str = None):
        """训练模型"""
        if save_dir is None:
            save_dir = "/root/GRL-tensortuing/experiment930/checkpoints/pretrain"
        os.makedirs(save_dir, exist_ok=True)
        
        # 加载数据
        dataloader = self.load_offline_data(data_path)
        
        # 由于数据量小，全部用作训练集
        train_loader = dataloader
        
        print(f"训练集大小: {len(train_loader.dataset)}")
        print(f"Batch数量: {len(train_loader)}")
        
        # 训练循环
        best_train_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.num_epochs}")
            
            # 训练
            train_loss = self.train_epoch(train_loader)
            
            print(f"Epoch {epoch+1}: train_loss = {train_loss:.6f}")
            
            # 保存最佳模型
            if train_loss < best_train_loss:
                best_train_loss = train_loss
                checkpoint_path = os.path.join(save_dir, "best_diffusion_model.pth")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.diffusion_model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': train_loss,
                }, checkpoint_path)
                print(f"保存最佳模型: {checkpoint_path}")
            
            # 定期保存
            if (epoch + 1) % 10 == 0:
                checkpoint_path = os.path.join(save_dir, f"diffusion_model_epoch_{epoch+1}.pth")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.diffusion_model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': train_loss,
                }, checkpoint_path)
                print(f"保存检查点: {checkpoint_path}")
        
        print(f"\n训练完成! 最佳训练损失: {best_train_loss:.6f}")
        
        # 保存最终模型
        final_checkpoint_path = os.path.join(save_dir, "final_diffusion_model.pth")
        torch.save({
            'epoch': self.num_epochs,
            'model_state_dict': self.diffusion_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_loss': train_loss,
        }, final_checkpoint_path)
        print(f"保存最终模型: {final_checkpoint_path}")


def main():
    """主函数"""
    print("开始Diffusion模型预训练...")
    
    # 检查设备
    device = "cuda:4"
    if not torch.cuda.is_available():
        print("警告: CUDA不可用，使用CPU")
        device = "cpu"
    else:
        print(f"使用设备: {device}")
        print(f"GPU内存: {torch.cuda.get_device_properties(device).total_memory / 1e9:.1f} GB")
    
    # 创建预训练器
    pretrainer = DiffusionPretrainer(device=device)
    
    # 离线数据路径
    data_path = "/root/GRL-tensortuing/experiment930/offline_data/soter_extracted_data.npz"
    
    if not os.path.exists(data_path):
        print(f"错误: 离线数据文件不存在: {data_path}")
        print("请先运行 extract_soter_data.py 提取数据")
        return
    
    # 开始训练
    pretrainer.train(data_path)


if __name__ == '__main__':
    main() 