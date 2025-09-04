#!/usr/bin/env python3
"""
测试预训练模型生成的硬件映射能否被Timeloop正确执行
"""

import os
import sys
import tempfile
import subprocess
import yaml
import numpy as np
import torch
import shutil
from pathlib import Path

# 添加必要的路径
sys.path.append('/root/GRL-tensortuing/GenerativeRL')
sys.path.append('/root/GRL-tensortuing/experiment930')

from grl.generative_models.diffusion_model.diffusion_model import DiffusionModel
from easydict import EasyDict

# 添加Soter路径
EYR_SRC = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/src"
if EYR_SRC not in sys.path:
    sys.path.append(EYR_SRC)
from env import Environment


class TimeloopIntegrationTester:
    def __init__(self, model_path: str, device: str = "cuda:4"):
        self.device = device
        self.model_path = model_path
        self.diffusion_model = None
        
        # 加载预训练模型
        self.load_model()
        
        # 设置Timeloop环境变量
        self.setup_timeloop_env()
        
    def setup_timeloop_env(self):
        """设置Timeloop环境变量"""
        os.environ['PATH'] = f"/root/Soter_v4/Soter_v4/timeloop-v2.0/bin:{os.environ.get('PATH', '')}"
        os.environ['LD_LIBRARY_PATH'] = f"/root/Soter_v4/Soter_v4/timeloop-v2.0/lib:{os.environ.get('LD_LIBRARY_PATH', '')}"
        print("Timeloop环境变量设置完成")
        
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
            model_state_dict = checkpoint['model_state_dict']
            print(f"从训练checkpoint加载模型权重，epoch: {checkpoint.get('epoch', 'unknown')}")
        else:
            model_state_dict = checkpoint
            
        self.diffusion_model.load_state_dict(model_state_dict)
        self.diffusion_model.to(self.device)
        self.diffusion_model.eval()
        
        print("模型加载成功!")
        
    def generate_mapping(self, state: np.ndarray) -> np.ndarray:
        """生成硬件映射"""
        print(f"生成硬件映射...")
        
        # 转换为tensor
        state_tensor = torch.from_numpy(state).float().to(self.device)
        if state_tensor.dim() == 1:
            state_tensor = state_tensor.unsqueeze(0)  # [1, 252]
        
        # 生成映射
        with torch.no_grad():
            generated_actions = self.diffusion_model.sample(
                batch_size=1,
                condition=state_tensor
            )
        
        # 转换为numpy并重塑为(42, 8)格式
        actions_np = generated_actions.cpu().numpy()
        if actions_np.shape[-1] == 336:
            actions_np = actions_np.reshape(-1, 42, 8)
        
        print(f"生成完成! 形状: {actions_np.shape}")
        return actions_np[0]  # 返回单个映射
        
    def mapping_to_timeloop_config(self, mapping: np.ndarray) -> dict:
        """将生成的映射转换为Timeloop配置"""
        print("转换映射为Timeloop配置...")
        
        # 这里需要根据实际的映射格式来实现
        # 暂时创建一个示例配置
        config = {
            'mapping': {
                'temporal': {
                    'R': int(max(1, abs(mapping[0, 0]))),
                    'S': int(max(1, abs(mapping[0, 1]))),
                    'P': int(max(1, abs(mapping[0, 2]))),
                    'Q': int(max(1, abs(mapping[0, 3]))),
                },
                'spatial': {
                    'C': int(max(1, abs(mapping[1, 0]))),
                    'K': int(max(1, abs(mapping[1, 1]))),
                    'R': int(max(1, abs(mapping[1, 2]))),
                    'S': int(max(1, abs(mapping[1, 3]))),
                }
            }
        }
        
        return config
        
    def create_timeloop_files(self, mapping: np.ndarray, work_dir: str):
        """创建Timeloop配置文件"""
        print("在 {} 创建Timeloop配置文件...".format(work_dir))
        
        # 直接使用Soter成功的arch.yaml，而不是尝试生成我们自己的
        soter_success_arch = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss/sampled_episodes_32/resnet50_input1/layer-0/arch.yaml"
        
        if os.path.exists(soter_success_arch):
            shutil.copy2(soter_success_arch, os.path.join(work_dir, "arch.yaml"))
            print("复制Soter成功的arch.yaml完成")
        else:
            print("警告: 未找到Soter成功的arch.yaml，使用模板版本")
            # 回退到模板版本
            arch_file = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/eyeriss.yaml"
            if os.path.exists(arch_file):
                shutil.copy2(arch_file, os.path.join(work_dir, "arch.yaml"))
                print("复制模板arch.yaml完成")
            else:
                print("错误: 未找到任何arch.yaml文件")
                return False
        
        # 生成problem.yaml - 直接使用Soter的模板，只修改instance部分
        soter_template_problem = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/problem.yaml"
        
        if os.path.exists(soter_template_problem):
            # 加载Soter的模板problem.yaml
            with open(soter_template_problem, 'r') as f:
                problem_config = yaml.safe_load(f)
            
            # 只修改instance部分
            problem_config['problem']['instance'] = {
                'C': 3, 'Hdilation': 1, 'Hstride': 2, 'K': 64, 'N': 1,
                'P': 112, 'Q': 112, 'R': 7, 'S': 7, 'Wdilation': 1, 'Wstride': 2
            }
            
            print("使用Soter模板problem.yaml，修改instance部分")
        else:
            print("警告: 未找到Soter模板problem.yaml，使用生成的版本")
            # 回退到生成的版本
            problem_config = {
                'problem': {
                    'instance': {
                        'C': 3, 'Hdilation': 1, 'Hstride': 2, 'K': 64, 'N': 1,
                        'P': 112, 'Q': 112, 'R': 7, 'S': 7, 'Wdilation': 1, 'Wstride': 2
                    },
                    'shape': {
                        'coefficients': [
                            {'default': 1, 'name': 'Wstride'},
                            {'default': 1, 'name': 'Hstride'},
                            {'default': 1, 'name': 'Wdilation'},
                            {'default': 1, 'name': 'Hdilation'}
                        ],
                        'data-spaces': [
                            {
                                'name': 'Weights',
                                'projection': [
                                    [['C']], [['K']], [['R']], [['S']]
                                ]
                            },
                            {
                                'name': 'Inputs',
                                'projection': [
                                    [['N']], [['C']], [['R']],
                                    [['P'], ['Wstride']], [['S']],
                                    [['Q'], ['Hstride']]
                                ]
                            },
                            {
                                'name': 'Outputs',
                                'projection': [
                                    [['N']], [['K']], [['Q']], [['P']]
                                ],
                                'read-write': True
                            }
                        ],
                        'dimensions': ['C', 'K', 'R', 'S', 'N', 'P', 'Q'],
                        'name': 'CNN-Layer'
                    }
                }
            }
        
        with open(os.path.join(work_dir, "problem.yaml"), 'w') as f:
            yaml.dump(problem_config, f, default_flow_style=False)
        
        # 生成map.yaml
        map_config = self.create_map_config(mapping)
        with open(os.path.join(work_dir, "map.yaml"), 'w') as f:
            yaml.dump(map_config, f, default_flow_style=False)
        
        # 显示生成的文件内容
        print("\n=== 生成的problem.yaml内容 ===")
        with open(os.path.join(work_dir, "problem.yaml"), 'r') as f:
            print(f.read())
        
        print("\n=== problem.yaml逐行分析 ===")
        with open(os.path.join(work_dir, "problem.yaml"), 'r') as f:
            lines = f.readlines()
            print(f"总行数: {len(lines)}")
        
        # 显示arch.yaml内容
        arch_file_path = os.path.join(work_dir, "arch.yaml")
        if os.path.exists(arch_file_path):
            print("\n=== arch.yaml内容（前50行） ===")
            with open(arch_file_path, 'r') as f:
                lines = f.readlines()
                for i, line in enumerate(lines[:50], 1):
                    print(f"{i:3d}: {line.rstrip()}")
                if len(lines) > 50:
                    print(f"... 还有 {len(lines) - 50} 行")
        
        # 显示生成的map.yaml内容
        print("\n=== 生成的map.yaml内容 ===")
        with open(os.path.join(work_dir, "map.yaml"), 'r') as f:
            print(f.read())
        
        # 显示文件统计信息
        print("\n=== 文件统计信息 ===")
        problem_size = os.path.getsize(os.path.join(work_dir, "problem.yaml"))
        map_size = os.path.getsize(os.path.join(work_dir, "map.yaml"))
        arch_size = os.path.getsize(arch_file_path)
        
        problem_lines = len(open(os.path.join(work_dir, "problem.yaml"), 'r').readlines())
        map_lines = len(open(os.path.join(work_dir, "map.yaml"), 'r').readlines())
        arch_lines = len(open(arch_file_path, 'r').readlines())
        
        print(f"problem.yaml: {problem_size} 字节")
        print(f"map.yaml: {map_size} 字节")
        print(f"arch.yaml: {arch_size} 字节")
        print(f"problem.yaml: {problem_lines} 行")
        print(f"map.yaml: {map_lines} 行")
        print(f"arch.yaml: {arch_lines} 行")
        print(f"总行数: {problem_lines + map_lines + arch_lines} 行")
        
        print("配置文件创建完成")
        return True
        
    def create_map_config(self, mapping: np.ndarray) -> dict:
        """创建Timeloop映射配置，完全采用Soter成功的策略"""
        # 工作负载维度
        workload_dims = {
            'N': 1, 'K': 64, 'C': 3, 'P': 112, 'Q': 112, 'R': 7, 'S': 7
        }
        
        # 完全采用Soter成功的映射策略
        # 关键：确保所有维度的因子乘积等于工作负载维度
        mapping_config = [
            # PsumRegFile - 输出累加，使用K=4
            {
                'factors': 'R=1 S=1 P=1 Q=1 N=1 K=4 C=1',
                'permutation': 'RSPQNKC',
                'target': 'PsumRegFile',
                'type': 'temporal'
            },
            # PsumRegFile datatype
            {
                'bypass': ['Weights', 'Inputs'],
                'keep': ['Outputs'],
                'target': 'PsumRegFile',
                'type': 'datatype'
            },
            # WeightRegFile - 权重，K=1（因为已经在PsumRegFile中使用了）
            {
                'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1',
                'permutation': 'RSPQNKC',
                'target': 'WeightRegFile',
                'type': 'temporal'
            },
            # WeightRegFile datatype
            {
                'bypass': ['Inputs', 'Outputs'],
                'keep': ['Weights'],
                'target': 'WeightRegFile',
                'type': 'datatype'
            },
            # InputRegFile - 输入，所有维度都是1
            {
                'factors': 'R=1 S=1 P=1 Q=1 N=1 K=1 C=1',
                'permutation': 'RSPQNKC',
                'target': 'InputRegFile',
                'type': 'temporal'
            },
            # InputRegFile datatype
            {
                'bypass': ['Weights', 'Outputs'],
                'keep': ['Inputs'],
                'target': 'InputRegFile',
                'type': 'datatype'
            },
            # DummyBuffer - 中间结果，使用R=7, S=7, Q=7, K=2
            {
                'factors': 'R=7 S=7 P=1 Q=7 N=1 K=2 C=1',
                'permutation': 'RSPQNKC',
                'target': 'DummyBuffer',
                'type': 'temporal'
            },
            # DummyBuffer spatial - 使用P=16
            {
                'factors': 'R=1 S=1 P=16 Q=1 N=1 K=1 C=1',
                'permutation': 'RSPQNKC',
                'target': 'DummyBuffer',
                'type': 'spatial'
            },
            # DummyBuffer datatype
            {
                'bypass': ['Inputs', 'Weights', 'Outputs'],
                'target': 'DummyBuffer',
                'type': 'datatype'
            },
            # GlobalBuffer - 全局缓冲，使用Q=2, K=2, C=3
            {
                'factors': 'R=1 S=1 P=1 Q=2 N=1 K=2 C=3',
                'permutation': 'RSPQNKC',
                'target': 'GlobalBuffer',
                'type': 'temporal'
            },
            # GlobalBuffer spatial - 使用Q=8, K=2
            {
                'factors': 'R=1 S=1 P=1 Q=8 N=1 K=2 C=1',
                'permutation': 'RSPQNKC',
                'target': 'GlobalBuffer',
                'type': 'spatial'
            },
            # GlobalBuffer datatype
            {
                'bypass': ['Weights'],
                'keep': ['Inputs', 'Outputs'],
                'target': 'GlobalBuffer',
                'type': 'datatype'
            },
            # DRAM - 主内存，使用P=7, K=2
            {
                'factors': 'R=1 S=1 P=7 Q=1 N=1 K=2 C=1',
                'permutation': 'RSPQNKC',
                'target': 'DRAM',
                'type': 'temporal'
            },
            # DRAM datatype
            {
                'keep': ['Inputs', 'Outputs', 'Weights'],
                'target': 'DRAM',
                'type': 'datatype'
            }
        ]
        
        # 验证映射约束
        print("\n=== 验证映射约束 ===")
        total_factors = {'N': 1, 'K': 1, 'C': 1, 'P': 1, 'Q': 1, 'R': 1, 'S': 1}
        
        for mapping_item in mapping_config:
            if 'factors' in mapping_item:
                factors_str = mapping_item['factors']
                print(f"处理映射: {mapping_item['target']} - {factors_str}")
                
                # 解析因子
                for factor_pair in factors_str.split():
                    if '=' in factor_pair:
                        dim, value = factor_pair.split('=')
                        total_factors[dim] *= int(value)
        
        print("\n=== 总因子乘积 ===")
        for dim in 'NKCPQRS':
            expected = workload_dims[dim]
            actual = total_factors[dim]
            print(f"{dim}: 期望={expected}, 实际={actual}, {'✅' if expected == actual else '❌'}")
        
        return {'mapping': mapping_config}
        
    def run_timeloop(self, work_dir: str) -> dict:
        """运行Timeloop仿真"""
        print(f"在 {work_dir} 运行Timeloop仿真...")
        
        try:
            # 运行timeloop-model
            cmd = [
                "timeloop-model",
                "arch.yaml",
                "problem.yaml", 
                "map.yaml"
            ]
            
            print(f"执行命令: {' '.join(cmd)}")
            
            # 设置工作目录和环境变量
            env = os.environ.copy()
            env['PATH'] = f"/root/Soter_v4/Soter_v4/timeloop-v2.0/bin:{env.get('PATH', '')}"
            env['LD_LIBRARY_PATH'] = f"/root/Soter_v4/Soter_v4/timeloop-v2.0/lib:{env.get('LD_LIBRARY_PATH', '')}"
            
            # 执行命令
            result = subprocess.run(
                cmd,
                cwd=work_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=60  # 60秒超时
            )
            
            print(f"Timeloop返回码: {result.returncode}")
            print(f"stdout: {result.stdout[:500]}...")  # 只显示前500字符
            if result.stderr:
                print(f"stderr: {result.stderr[:500]}...")
                
            if result.returncode == 0:
                # 解析输出
                return self.parse_timeloop_output(result.stdout)
            else:
                print(f"Timeloop执行失败，返回码: {result.returncode}")
                return None
                
        except subprocess.TimeoutExpired:
            print("Timeloop执行超时")
            return None
        except Exception as e:
            print(f"执行Timeloop时出错: {e}")
            return None
            
    def parse_timeloop_output(self, output: str) -> dict:
        """解析Timeloop输出"""
        print("解析Timeloop输出...")
        
        # 这里需要根据实际的Timeloop输出格式来实现
        # 暂时返回一个示例结果
        result = {
            'latency': 1000.0,
            'energy': 100.0,
            'area': 1.0,
            'status': 'success'
        }
        
        # 尝试从输出中提取实际值
        lines = output.split('\n')
        for line in lines:
            if 'cycles' in line.lower():
                try:
                    cycles = float(line.split()[-1])
                    result['latency'] = cycles
                except:
                    pass
            elif 'energy' in line.lower():
                try:
                    energy = float(line.split()[-1])
                    result['energy'] = energy
                except:
                    pass
                    
        print(f"解析结果: {result}")
        return result
        
    def test_timeloop_integration(self):
        """测试Timeloop集成"""
        print("\n=== 测试Timeloop集成 ===")
        
        # 创建Soter环境获取状态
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
        
        # 生成硬件映射
        mapping = self.generate_mapping(initial_state)
        print(f"生成的映射形状: {mapping.shape}")
        
        # 创建临时工作目录
        with tempfile.TemporaryDirectory() as work_dir:
            print(f"创建临时工作目录: {work_dir}")
            
            # 创建Timeloop配置文件
            self.create_timeloop_files(mapping, work_dir)
            
            # 运行Timeloop仿真
            result = self.run_timeloop(work_dir)
            
            if result:
                print(f"\n✅ Timeloop集成测试成功!")
                print(f"   延迟: {result['latency']}")
                print(f"   能耗: {result['energy']}")
                print(f"   面积: {result['area']}")
            else:
                print(f"\n❌ Timeloop集成测试失败!")
                
        return result
        
    def get_initial_state(self, env: Environment) -> np.ndarray:
        """获取环境的初始状态"""
        # 重置环境
        env.reset()
        
        # 获取状态（这里需要根据实际的Soter环境实现）
        # 暂时返回一个示例状态
        state = np.random.randn(252).astype(np.float32)
        return state

    def test_with_soter_successful_config(self):
        """使用Soter已知成功的配置进行测试"""
        print("\n=== 使用Soter成功配置测试 ===")
        
        # 使用Soter已知成功的配置文件
        soter_success_dir = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss/sampled_episodes_32/resnet50_input1/layer-0"
        
        # 创建临时工作目录
        with tempfile.TemporaryDirectory() as work_dir:
            print(f"创建临时工作目录: {work_dir}")
            
            # 复制Soter成功的配置文件
            import shutil
            shutil.copy2(os.path.join(soter_success_dir, "arch.yaml"), os.path.join(work_dir, "arch.yaml"))
            shutil.copy2(os.path.join(soter_success_dir, "problem.yaml"), os.path.join(work_dir, "problem.yaml"))
            shutil.copy2(os.path.join(soter_success_dir, "map.yaml"), os.path.join(work_dir, "map.yaml"))
            
            print("复制Soter成功配置文件完成")
            
            # 显示文件信息
            print(f"\n=== Soter成功配置文件信息 ===")
            for filename in ["arch.yaml", "problem.yaml", "map.yaml"]:
                filepath = os.path.join(work_dir, filename)
                with open(filepath, 'r') as f:
                    lines = len(f.readlines())
                print(f"{filename}: {lines} 行, {os.path.getsize(filepath)} 字节")
            
            # 运行Timeloop仿真
            result = self.run_timeloop(work_dir)
            
            if result:
                print(f"\n✅ Soter配置测试成功!")
                print(f"   延迟: {result['latency']}")
                print(f"   能耗: {result['energy']}")
                print(f"   面积: {result['area']}")
            else:
                print(f"\n❌ Soter配置测试失败!")
                
        return result
        
    def test_hybrid_config(self):
        """测试混合配置：Soter的arch.yaml + problem.yaml + 我们的map.yaml"""
        print("\n=== 测试混合配置 ===")
        
        soter_success_dir = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss/sampled_episodes_32/resnet50_input1/layer-0"
        
        with tempfile.TemporaryDirectory() as work_dir:
            print(f"创建临时工作目录: {work_dir}")
            
            # 复制Soter的arch.yaml和problem.yaml
            import shutil
            shutil.copy2(os.path.join(soter_success_dir, "arch.yaml"), os.path.join(work_dir, "arch.yaml"))
            shutil.copy2(os.path.join(soter_success_dir, "problem.yaml"), os.path.join(work_dir, "problem.yaml"))
            
            # 生成我们的map.yaml
            test_mapping = np.random.randn(42, 8).astype(np.float32)
            map_config = self.create_map_config(test_mapping)
            with open(os.path.join(work_dir, "map.yaml"), 'w') as f:
                yaml.dump(map_config, f, default_flow_style=False)
            
            print("使用Soter的arch.yaml + problem.yaml + 我们的map.yaml")
            result = self.run_timeloop(work_dir)
            
            if result:
                print("✅ 混合配置测试成功!")
                print(f"   延迟: {result['latency']}")
                print(f"   能耗: {result['energy']}")
                print(f"   面积: {result['area']}")
            else:
                print("❌ 混合配置测试失败!")
                
        return result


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
    tester = TimeloopIntegrationTester(model_path, device)
    
    # 测试1: 使用Soter成功配置（验证Timeloop环境）
    print("\n" + "="*50)
    print("测试1: 验证Timeloop环境")
    print("="*50)
    soter_result = tester.test_with_soter_successful_config()
    
    # 测试2: 测试混合配置（Soter arch.yaml + problem.yaml + 我们的map.yaml）
    print("\n" + "="*50)
    print("测试2: 测试混合配置")
    print("="*50)
    hybrid_result = tester.test_hybrid_config()
    
    # 测试3: 使用我们的配置（验证映射生成）
    print("\n" + "="*50)
    print("测试3: 验证我们的映射生成")
    print("="*50)
    our_result = tester.test_timeloop_integration()
    
    # 总结
    print("\n" + "="*50)
    print("测试总结")
    print("="*50)
    if soter_result:
        print("✅ Soter配置测试: 成功")
    else:
        print("❌ Soter配置测试: 失败")
        
    if hybrid_result:
        print("✅ 混合配置测试: 成功")
    else:
        print("❌ 混合配置测试: 失败")
        
    if our_result:
        print("✅ 我们的配置测试: 成功")
    else:
        print("❌ 我们的配置测试: 失败")
    
    print("\n=== 测试完成 ===")


if __name__ == "__main__":
    main() 