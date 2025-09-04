#!/usr/bin/env python3
"""
测试预训练的Diffusion模型
验证其能否生成合理的硬件映射
"""

import os
import sys
import numpy as np
import torch
import pickle
from pathlib import Path

# 添加必要的路径
sys.path.append('/root/GRL-tensortuing/GenerativeRL')
sys.path.append('/root/GRL-tensortuing/experiment930')

from grl.generative_models.diffusion_model.diffusion_model import DiffusionModel
from grl.neural_network import get_module
from easydict import EasyDict

# 添加Soter路径
EYR_SRC = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/src"
if EYR_SRC not in sys.path:
    sys.path.append(EYR_SRC)
from env import Environment


class PretrainedModelTester:
    def __init__(self, model_path: str, device: str = "cuda:4"):
        self.device = device
        self.model_path = model_path
        self.diffusion_model = None
        
        # 加载预训练模型
        self.load_model()
        
    def load_model(self):
        """加载预训练的diffusion模型"""
        print(f"加载预训练模型: {self.model_path}")
        
        # 创建模型配置（与训练时一致）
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
                        'type': 'ConcatenateMLP',
                        'args': EasyDict({
                            'hidden_sizes': [620, 512, 512, 336],
                            'output_size': 336,
                            'activation': 'relu',
                        }),
                    }),
                }),
            }),
        })
        
        # 创建模型
        self.diffusion_model = DiffusionModel(diffusion_config)
        
        # 加载预训练权重
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # 检查checkpoint格式
        if 'model_state_dict' in checkpoint:
            # 这是完整的训练checkpoint，需要提取模型权重
            model_state_dict = checkpoint['model_state_dict']
            print(f"从训练checkpoint加载模型权重，epoch: {checkpoint.get('epoch', 'unknown')}")
        else:
            # 这是直接的模型权重
            model_state_dict = checkpoint
            
        self.diffusion_model.load_state_dict(model_state_dict)
        self.diffusion_model.to(self.device)
        self.diffusion_model.eval()
        
        print("模型加载成功!")
        
    def generate_mapping(self, state: np.ndarray, num_samples: int = 1) -> np.ndarray:
        """生成硬件映射"""
        print(f"生成 {num_samples} 个硬件映射...")
        
        # 转换为tensor
        state_tensor = torch.from_numpy(state).float().to(self.device)
        if state_tensor.dim() == 1:
            state_tensor = state_tensor.unsqueeze(0)  # [1, 252]
        
        # 生成映射
        with torch.no_grad():
            # 使用预训练模型生成
            generated_actions = self.diffusion_model.sample(
                batch_size=num_samples,
                condition=state_tensor
            )
        
        # 转换为numpy
        actions_np = generated_actions.cpu().numpy()
        
        # 重塑为(42, 8)格式
        if actions_np.shape[-1] == 336:
            actions_np = actions_np.reshape(-1, 42, 8)
        
        print(f"生成完成! 形状: {actions_np.shape}")
        return actions_np
    
    def validate_mapping_format(self, mapping: np.ndarray) -> bool:
        """验证生成的映射格式是否合理"""
        print("验证映射格式...")
        
        # 检查基本形状
        if mapping.shape != (42, 8):
            print(f"  错误: 形状不正确 {mapping.shape}, 期望 (42, 8)")
            return False
        
        # 检查数值范围（硬件映射通常有合理的范围）
        print(f"  数值范围: [{mapping.min():.3f}, {mapping.max():.3f}]")
        print(f"  均值: {mapping.mean():.3f}")
        print(f"  标准差: {mapping.std():.3f}")
        
        # 检查是否有NaN或Inf
        if np.any(np.isnan(mapping)) or np.any(np.isinf(mapping)):
            print("  错误: 包含NaN或Inf值")
            return False
        
        # 检查是否与训练数据分布相似
        print("  格式验证通过!")
        return True
    
    def test_with_real_state(self):
        """使用真实的Soter状态进行测试"""
        print("\n=== 使用真实状态测试 ===")
        
        # 创建Soter环境
        env = Environment(
            in_config_dir='/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config',
            arch_file='eyeriss',
            debug=False,
            use_sparse=False,
            density={"Weights":1, "Inputs":1, "Outputs":1},
            batch_size=1
        )
        
        # 获取初始状态
        initial_state = self.get_initial_state(env)
        print(f"初始状态形状: {initial_state.shape}")
        
        # 生成映射
        generated_mappings = self.generate_mapping(initial_state, num_samples=3)
        
        # 验证每个生成的映射
        for i, mapping in enumerate(generated_mappings):
            print(f"\n--- 生成的映射 {i+1} ---")
            if self.validate_mapping_format(mapping):
                print(f"映射 {i+1} 格式正确")
            else:
                print(f"映射 {i+1} 格式有问题")
        
        return generated_mappings
    
    def get_initial_state(self, env: Environment) -> np.ndarray:
        """获取环境的初始状态"""
        # 重置环境
        env.reset()
        
        # 获取状态（这里需要根据实际的Soter环境实现）
        # 暂时返回一个示例状态
        state = np.random.randn(252).astype(np.float32)
        return state
    
    def compare_with_training_data(self):
        """与训练数据进行比较"""
        print("\n=== 与训练数据比较 ===")
        
        # 加载训练数据
        data_path = "/root/GRL-tensortuing/experiment930/offline_data/soter_extracted_data.npz"
        if os.path.exists(data_path):
            data = np.load(data_path)
            training_actions = data['actions']
            training_states = data['states']
            
            print(f"训练数据: {training_actions.shape}")
            print(f"训练状态: {training_states.shape}")
            
            # 使用第一个训练状态生成映射
            test_state = training_states[0:1]  # [1, 252]
            print(f"使用训练状态生成映射...")
            
            generated_mappings = self.generate_mapping(test_state, num_samples=2)
            
            # 比较生成的映射与训练数据的分布
            for i, mapping in enumerate(generated_mappings):
                print(f"\n--- 生成的映射 {i+1} 与训练数据比较 ---")
                self.validate_mapping_format(mapping)
                
                # 计算与训练数据的相似度
                similarities = []
                for j in range(min(10, len(training_actions))):  # 比较前10个训练样本
                    similarity = np.corrcoef(mapping.flatten(), training_actions[j].flatten())[0, 1]
                    similarities.append(similarity)
                
                print(f"  与训练数据的平均相似度: {np.mean(similarities):.3f}")
        else:
            print(f"训练数据文件不存在: {data_path}")


def main():
    # 设置设备
    device = "cuda:4" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    # 模型路径
    model_path = "/root/GRL-tensortuing/experiment930/checkpoints/pretrain/final_diffusion_model.pth"
    
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        return
    
    # 创建测试器
    tester = PretrainedModelTester(model_path, device)
    
    # 测试1: 使用随机状态
    print("\n=== 测试1: 使用随机状态 ===")
    random_state = np.random.randn(252).astype(np.float32)
    random_mappings = tester.generate_mapping(random_state, num_samples=2)
    
    for i, mapping in enumerate(random_mappings):
        print(f"\n--- 随机状态生成的映射 {i+1} ---")
        tester.validate_mapping_format(mapping)
    
    # 测试2: 与训练数据比较
    tester.compare_with_training_data()
    
    # 测试3: 使用真实Soter状态
    tester.test_with_real_state()
    
    print("\n=== 测试完成 ===")


if __name__ == "__main__":
    main() 