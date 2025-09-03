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
        self.output_dim = 336  # action需要扁平化到42*8=336维
        
        # 创建模型
        self.diffusion_model = self._create_diffusion_model()
        
        # 训练参数 - 现在有更多数据，可以调整参数
        self.lr = 1e-4
        self.num_epochs = 100  # 增加epoch数，因为数据量大了
        self.batch_size = 32   # 增加batch size，因为数据量大了
        
        # 优化器
        self.optimizer = torch.optim.AdamW(
            self.diffusion_model.parameters(), 
            lr=self.lr,
            weight_decay=1e-4
        )
        
        # 损失函数
        self.criterion = nn.MSELoss()
        
    def _create_diffusion_model(self) -> DiffusionModel:
        """创建Diffusion模型"""
        
        # 创建DiffusionModel的完整配置
        diffusion_config = EasyDict({
            'device': self.device,
            'x_size': 336,  # action维度：42*8=336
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
                            'hidden_sizes': [620, 512, 512, 336],  # 第一层匹配连接后的输入维度：32+252+336=620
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
        
        # 加载npz文件
        data = np.load(data_path)
        states = data['states']      # [N, 252]
        actions = data['actions']    # [N, 42, 6]
        
        print(f"数据形状: states={states.shape}, actions={actions.shape}")
        
        # 将actions扁平化到252维
        actions_flat = actions.reshape(actions.shape[0], -1)  # [N, 252]
        
        # 转换为tensor
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.FloatTensor(actions_flat).to(self.device)
        
        # 创建数据集
        dataset = TensorDataset(states_tensor, actions_tensor)
        dataloader = DataLoader(
            dataset, 
            batch_size=self.batch_size, 
            shuffle=True,
            drop_last=False  # 不丢弃最后一个不完整的batch
        )
        
        return dataloader
    
    def train_epoch(self, dataloader: DataLoader) -> float:
        """训练一个epoch"""
        self.diffusion_model.train()
        total_loss = 0.0
        
        for batch_idx, (states, actions) in enumerate(tqdm(dataloader, desc="Training")):
            self.optimizer.zero_grad()
            
            # 前向传播 - 使用score_matching_loss
            # 对于无条件训练，我们使用actions作为输入，states作为条件
            loss = self.diffusion_model.score_matching_loss(
                x=actions,           # 目标动作
                condition=states,    # 条件（状态）
                weighting_scheme="vanilla",  # 使用vanilla权重方案
                average=True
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