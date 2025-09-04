"""
小型化扩散模型backbone
优化模型规模以提高训练效率和稳定性
"""
import torch
import torch.nn as nn
from typing import Optional
from grl.utils.config import EasyDict
# from grl.generative_models.diffusion_model.diffusion_model import DiffusionModel
try:
    from grl.generative_models.diffusion_model.diffusion_model import DiffusionModel
except ImportError:
    # 如果grl模块不可用，创建一个简单的替代类
    class DiffusionModel(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            print("Warning: Using simplified DiffusionModel replacement")
        
        def forward(self, x, t=None, condition=None):
            return x  # 简单的直通


class CompactMLPBackbone(nn.Module):
    """紧凑型MLP backbone"""
    
    def __init__(self, 
                 input_dim: int = 252,  # state维度
                 action_dim: int = 336,  # action维度
                 hidden_dim: int = 256,  # 减小隐藏层
                 num_layers: int = 3,    # 减少层数
                 time_embed_dim: int = 32):  # 减小时间嵌入
        super().__init__()
        
        self.time_embed_dim = time_embed_dim
        self.input_dim = input_dim
        self.action_dim = action_dim
        
        # 时间嵌入（简化版）
        self.time_embed = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )
        
        # 主干网络
        total_input_dim = input_dim + action_dim + time_embed_dim
        
        layers = []
        layers.append(nn.Linear(total_input_dim, hidden_dim))
        layers.append(nn.SiLU())
        
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.SiLU())
            layers.append(nn.Dropout(0.1))  # 添加dropout防止过拟合
        
        layers.append(nn.Linear(hidden_dim, action_dim))
        
        self.backbone = nn.Sequential(*layers)
        
        # 参数初始化
        self._init_weights()
    
    def _init_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
    
    def forward(self, t: torch.Tensor, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: 时间步 (B,)
            x: 噪声化动作 (B, 336)
            condition: 条件（状态） (B, 252)
        Returns:
            预测噪声 (B, 336)
        """
        # 时间嵌入
        t_embed = self.time_embed(t.unsqueeze(-1))  # (B, time_embed_dim)
        
        # 拼接输入
        combined = torch.cat([condition, x, t_embed], dim=-1)  # (B, 252+336+32)
        
        # 前向传播
        output = self.backbone(combined)  # (B, 336)
        
        return output


class CompactTransformerBackbone(nn.Module):
    """紧凑型Transformer backbone"""
    
    def __init__(self,
                 input_dim: int = 252,
                 action_dim: int = 336,
                 d_model: int = 128,  # 减小模型维度
                 nhead: int = 4,      # 减少注意力头
                 num_layers: int = 2, # 减少层数
                 time_embed_dim: int = 32):
        super().__init__()
        
        self.d_model = d_model
        self.time_embed_dim = time_embed_dim
        self.action_dim = action_dim
        
        # 输入投影
        self.input_proj = nn.Linear(input_dim, d_model)
        self.action_proj = nn.Linear(action_dim, d_model)
        self.time_proj = nn.Linear(time_embed_dim, d_model)
        
        # 时间嵌入
        self.time_embed = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )
        
        # Transformer层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,  # 减小FFN维度
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 输出投影
        self.output_proj = nn.Linear(d_model, action_dim)
        
        # 位置编码（简化版）
        self.pos_encoding = nn.Parameter(torch.randn(3, d_model) * 0.02)
    
    def forward(self, t: torch.Tensor, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: 时间步 (B,)
            x: 噪声化动作 (B, 336)
            condition: 条件（状态） (B, 252)
        Returns:
            预测噪声 (B, 336)
        """
        B = x.shape[0]
        
        # 嵌入各个输入
        t_embed = self.time_embed(t.unsqueeze(-1))  # (B, time_embed_dim)
        cond_embed = self.input_proj(condition)      # (B, d_model)
        action_embed = self.action_proj(x)           # (B, d_model)
        time_embed = self.time_proj(t_embed)         # (B, d_model)
        
        # 构建序列 [condition, action, time]
        seq = torch.stack([cond_embed, action_embed, time_embed], dim=1)  # (B, 3, d_model)
        seq = seq + self.pos_encoding.unsqueeze(0)  # 添加位置编码
        
        # Transformer处理
        seq_out = self.transformer(seq)  # (B, 3, d_model)
        
        # 提取action对应的输出
        action_out = seq_out[:, 1, :]  # (B, d_model)
        
        # 投影到动作空间
        output = self.output_proj(action_out)  # (B, 336)
        
        return output


class CompactDiffusionPolicy(nn.Module):
    """紧凑型扩散策略"""
    
    def __init__(self, 
                 action_dim: int = 336,
                 condition_dim: int = 252,
                 hidden_dim: int = 256,
                 n_layers: int = 4,
                 device: str = 'cuda:4'):
        super().__init__()
        
        self.action_dim = action_dim
        self.condition_dim = condition_dim
        self.device = device
        
        # 使用紧凑型扩散模型
        self.diffusion_model = create_compact_diffusion_model('temporal_spatial', device)
        
    def forward(self, condition: torch.Tensor, training: bool = True, **kwargs) -> torch.Tensor:
        """前向传播"""
        if training:
            # 训练模式：返回噪声预测
            B = condition.shape[0]
            t = torch.randint(0, 1000, (B,), device=self.device)
            x = torch.randn(B, self.action_dim, device=self.device)
            return self.diffusion_model.model(t, x, condition=condition)
        else:
            # 推理模式：采样生成动作
            return self.sample(condition, **kwargs)
    
    def sample(self, condition: torch.Tensor, num_samples: int = 1, **kwargs) -> torch.Tensor:
        """采样生成动作"""
        B = condition.shape[0]
        
        # 使用扩散模型采样
        with torch.no_grad():
            # 初始噪声
            x = torch.randn(B * num_samples, self.action_dim, device=self.device)
            
            # 扩展条件
            if num_samples > 1:
                condition = condition.repeat_interleave(num_samples, dim=0)
            
            # 简化采样（使用DDPM反向过程）
            for t in reversed(range(0, 1000, 100)):  # 10步采样
                t_tensor = torch.full((B * num_samples,), t, device=self.device)
                noise_pred = self.diffusion_model.model(t_tensor, x, condition=condition)
                
                # DDPM更新步骤（简化版）
                alpha_t = 1 - t / 1000.0
                x = (x - (1 - alpha_t) * noise_pred) / torch.sqrt(torch.tensor(alpha_t))
        
        if num_samples > 1:
            x = x.view(B, num_samples, self.action_dim)
        
        return x


def create_compact_diffusion_model(backbone_type: str = 'temporal_spatial', device: str = 'cuda:4') -> DiffusionModel:
    """创建紧凑型扩散模型"""
    
    # 扩散模型配置（使用现有的TemporalSpatialResidualNet）
    if backbone_type == 'temporal_spatial':
        config = EasyDict({
            'device': device,
            'x_size': 336,
            'alpha': 1.0,
            'solver': EasyDict({
                'type': 'DPMSolver',
                'args': EasyDict({'order': 2, 'device': device, 'steps': 10})
            }),
            'path': EasyDict({
                'type': 'linear_vp_sde',
                'beta_0': 0.1,
                'beta_1': 20.0,
            }),
            'model': EasyDict({
                'type': 'noise_function',
                'args': EasyDict({
                    'backbone': EasyDict({
                        'type': 'TemporalSpatialResidualNet',
                        'args': EasyDict({
                            'hidden_sizes': [256, 128],  # 减小隐藏层
                            'output_dim': 336,
                            'input_dim': 336,
                            't_dim': 32,  # 时间维度
                            'condition_dim': 252,
                            'condition_hidden_dim': 128,  # 减小条件嵌入
                            't_condition_hidden_dim': 64  # 减小时间嵌入
                        })
                    })
                })
            }),
            't_encoder': EasyDict({
                'type': 'GaussianFourierProjectionTimeEncoder',
                'args': EasyDict({'embed_dim': 32, 'scale': 30.0})
            })
        })
    elif backbone_type == 'mlp':
        config = EasyDict({
            'device': device,
            'x_size': 336,
            'alpha': 1.0,
            'solver': EasyDict({
                'type': 'DPMSolver',
                'args': EasyDict({'order': 2, 'device': device, 'steps': 10})
            }),
            'path': EasyDict({
                'type': 'linear_vp_sde',
                'beta_0': 0.1,
                'beta_1': 20.0,
            }),
            'model': EasyDict({
                'type': 'noise_function',
                'args': EasyDict({
                    'backbone': EasyDict({
                        'type': 'ConcatenateMLP',  # 使用支持多输入的ConcatenateMLP
                        'args': EasyDict({
                            'hidden_sizes': [252 + 336 + 32, 256, 256],  # condition + x + t_embed
                            'output_size': 336,
                            'activation': 'silu',
                            'dropout': 0.1
                        })
                    })
                })
            }),
            't_encoder': EasyDict({
                'type': 'GaussianFourierProjectionTimeEncoder',
                'args': EasyDict({'embed_dim': 32, 'scale': 30.0})
            })
        })
    else:
        raise ValueError(f"不支持的backbone类型: {backbone_type}")
    
    return DiffusionModel(config)


if __name__ == "__main__":
    print("测试紧凑型扩散模型...")
    
    # 测试TemporalSpatial backbone
    print("\n1. 测试TemporalSpatial backbone:")
    ts_model = create_compact_diffusion_model('temporal_spatial', 'cpu')
    
    # 统计参数数量
    total_params = sum(p.numel() for p in ts_model.parameters())
    trainable_params = sum(p.numel() for p in ts_model.parameters() if p.requires_grad)
    print(f"   总参数: {total_params:,}")
    print(f"   可训练参数: {trainable_params:,}")
    
    # 测试前向传播
    B = 4
    t = torch.rand(B, 32)  # 修复：时间张量应该是2维 (B, t_dim)
    x = torch.randn(B, 336)
    condition = torch.randn(B, 252)
    
    with torch.no_grad():
        output = ts_model.model(t, x, condition=condition)
        print(f"   输入形状: t{t.shape}, x{x.shape}, condition{condition.shape}")
        print(f"   输出形状: {output.shape}")
    
    # 测试MLP backbone
    print("\n2. 测试MLP backbone:")
    try:
        mlp_model = create_compact_diffusion_model('mlp', 'cpu')
        
        total_params = sum(p.numel() for p in mlp_model.parameters())
        trainable_params = sum(p.numel() for p in mlp_model.parameters() if p.requires_grad)
        print(f"   总参数: {total_params:,}")
        print(f"   可训练参数: {trainable_params:,}")
        
        with torch.no_grad():
            output = mlp_model.model(t, x, condition=condition)
            print(f"   输入形状: t{t.shape}, x{x.shape}, condition{condition.shape}")
            print(f"   输出形状: {output.shape}")
    except Exception as e:
        print(f"   MLP backbone测试失败: {e}")
    
    print("\n✅ 紧凑型模型测试完成！")
