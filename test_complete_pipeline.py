#!/usr/bin/env python3
"""
测试完整的映射生成和Timeloop仿真流程
"""

import os
import sys
import tempfile
import numpy as np
import yaml
import torch
from adapters.solution_b_timeloop_adapter import SolutionBTimeloopAdapter
from runner.timeloop_runner import TimeloopRunner
from models.factor_tensor_representation import FactorTensorRepresentation
from models.feasibility_projector import FeasibilityProjector

def test_complete_pipeline():
    print("🔧 测试完整的映射生成和Timeloop仿真流程")
    
    # 初始化组件
    device = 'cpu'
    adapter = SolutionBTimeloopAdapter(device=device, enable_pmdp=True)
    
    # 测试问题大小
    problem_sizes = {
        'N': 1, 'K': 16, 'C': 8, 'P': 32, 'Q': 32, 'R': 3, 'S': 3
    }
    
    print(f"问题维度: {problem_sizes}")
    
    # 生成随机动作
    np.random.seed(42)
    action = torch.tensor(np.random.rand(336), dtype=torch.float32)  # 336维动作空间
    
    print(f"动作向量: {action[:5]}... (前5个元素)")
    
    # 创建临时目录
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"临时目录: {temp_dir}")
        
        try:
            # 创建配置文件
            print("📝 创建配置文件...")
            
            # 使用YAML格式（Soter项目标准格式）
            arch_config = {
                'architecture': {
                    'version': 0.3,
                    'subtree': [{
                        'name': 'System',
                        'attributes': {'technology': '45nm'},
                        'local': [{
                            'name': 'DRAM',
                            'class': 'DRAM',
                            'attributes': {
                                'type': 'LPDDR4',
                                'width': 64,
                                'word-bits': 16,
                                'block-size': 4
                            }
                        }],
                        'subtree': [{
                            'name': 'Eyeriss',
                            'attributes': {'technology': '45nm'},
                            'local': [{
                                'name': 'GlobalBuffer',
                                'class': 'smartbuffer_SRAM',
                                'attributes': {
                                    'memory_depth': 65536,
                                    'memory_width': 64,
                                    'n_banks': 32,
                                    'word-bits': 16,
                                    'block-size': 4
                                }
                            }],
                            'subtree': [{
                                'name': 'PE[0..167]',
                                'local': [
                                    {
                                        'name': 'PsumRegFile',
                                        'class': 'regfile',
                                        'attributes': {
                                            'entries': 1,
                                            'instances': 1,
                                            'word-bits': 16,
                                            'block-size': 1
                                        }
                                    },
                                    {
                                        'name': 'WeightRegFile',
                                        'class': 'regfile',
                                        'attributes': {
                                            'entries': 224,
                                            'instances': 1,
                                            'word-bits': 16,
                                            'block-size': 1
                                        }
                                    },
                                    {
                                        'name': 'InputRegFile',
                                        'class': 'regfile',
                                        'attributes': {
                                            'entries': 12,
                                            'instances': 1,
                                            'word-bits': 16,
                                            'block-size': 1
                                        }
                                    },
                                    {
                                        'name': 'MAC',
                                        'class': 'intmac',
                                        'attributes': {
                                            'word-bits': 16
                                        }
                                    }
                                ]
                            }]
                        }]
                    }]
                }
            }
            
            problem_config = {
                'problem': {
                    'shape': {
                        'name': 'CNN-Layer',
                        'dimensions': ['C', 'K', 'R', 'S', 'N', 'P', 'Q'],
                        'coefficients': [
                            {'name': 'Wstride', 'default': 1},
                            {'name': 'Hstride', 'default': 1},
                            {'name': 'Wdilation', 'default': 1},
                            {'name': 'Hdilation', 'default': 1}
                        ],
                        'data_spaces': [
                            {
                                'name': 'Weights',
                                'projection': [
                                    [['C']],
                                    [['K']],
                                    [['R']],
                                    [['S']]
                                ]
                            },
                            {
                                'name': 'Inputs',
                                'projection': [
                                    [['N']],
                                    [['C']],
                                    [['R', 'Wdilation'], ['P', 'Wstride']],
                                    [['S', 'Hdilation'], ['Q', 'Hstride']]
                                ]
                            },
                            {
                                'name': 'Outputs',
                                'projection': [
                                    [['N']],
                                    [['K']],
                                    [['Q']],
                                    [['P']]
                                ],
                                'read-write': True
                            }
                        ]
                    },
                    'instance': {
                        'C': problem_sizes['C'],
                        'Hdilation': 1,
                        'Hstride': 1,
                        'K': problem_sizes['K'],
                        'N': problem_sizes['N'],
                        'P': problem_sizes['P'],
                        'Q': problem_sizes['Q'],
                        'R': problem_sizes['R'],
                        'S': problem_sizes['S'],
                        'Wdilation': 1,
                        'Wstride': 1
                    }
                }
            }
            
            # 保存配置文件
            arch_path = os.path.join(temp_dir, 'arch.yaml')
            problem_path = os.path.join(temp_dir, 'problem.yaml')
            
            with open(arch_path, 'w') as f:
                yaml.dump(arch_config, f, default_flow_style=False)
            
            with open(problem_path, 'w') as f:
                yaml.dump(problem_config, f, default_flow_style=False)
            
            # 调试：复制配置文件到当前目录以便检查
            import shutil
            debug_dir = './debug_configs'
            os.makedirs(debug_dir, exist_ok=True)
            shutil.copy2(arch_path, os.path.join(debug_dir, 'arch.yaml'))
            shutil.copy2(problem_path, os.path.join(debug_dir, 'problem.yaml'))
            print(f"[DEBUG] 配置文件已复制到 {debug_dir}")
            
            # 生成映射配置
            print("📝 生成映射配置...")
            mapping_path = adapter.convert_phase1_action_to_mapping(
                action=action,
                arch_path=arch_path,
                problem_path=problem_path,
                output_dir=temp_dir
            )
            
            print(f"✅ 映射配置已生成: {mapping_path}")
            
            # 验证映射文件存在
            if not os.path.exists(mapping_path):
                print(f"❌ 映射文件不存在: {mapping_path}")
                return False
            
            # 运行Timeloop仿真
            print("🚀 开始Timeloop仿真...")
            runner = TimeloopRunner(workdir=temp_dir, timeout_seconds=60)
            
            try:
                metrics = runner.run()
                print(f"✅ 仿真成功! 指标: {metrics}")
                
                # 验证关键指标
                required_metrics = ['cycles', 'energy', 'utilization']
                for metric in required_metrics:
                    if metric not in metrics:
                        print(f"⚠️  缺少指标: {metric}")
                    else:
                        print(f"   {metric}: {metrics[metric]}")
                
                return True
                
            except Exception as e:
                print(f"❌ Timeloop仿真失败: {e}")
                return False
                
        except Exception as e:
            print(f"❌ 映射生成失败: {e}")
            import traceback
            traceback.print_exc()
            return False

def test_multiple_problems():
    """测试多个不同问题大小"""
    print("\n🔧 测试多个问题大小")
    
    problem_sets = [
        {'N': 1, 'K': 8, 'C': 4, 'P': 16, 'Q': 16, 'R': 1, 'S': 1},
        {'N': 1, 'K': 16, 'C': 8, 'P': 32, 'Q': 32, 'R': 3, 'S': 3},
        {'N': 1, 'K': 32, 'C': 16, 'P': 64, 'Q': 64, 'R': 5, 'S': 5},
    ]
    
    adapter = SolutionBTimeloopAdapter(device='cpu', enable_pmdp=True)
    success_count = 0
    
    for i, problem_sizes in enumerate(problem_sets):
        print(f"\n测试问题 {i+1}: {problem_sizes}")
        
        # 生成随机动作
        np.random.seed(42 + i)
        action = torch.tensor(np.random.rand(336), dtype=torch.float32)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                # 创建配置文件（YAML格式）
                arch_config = {
                    'architecture': {
                        'version': 0.3,
                        'subtree': [{
                            'name': 'System',
                            'attributes': {'technology': '45nm'},
                            'local': [{
                                'name': 'DRAM',
                                'class': 'DRAM',
                                'attributes': {
                                    'type': 'LPDDR4',
                                    'width': 64,
                                    'block-size': 8,
                                    'word-bits': 16
                                }
                            }],
                            'subtree': [{
                                'name': 'Eyeriss',
                                'attributes': {'technology': '45nm'},
                                'local': [{
                                    'name': 'GlobalBuffer',
                                    'class': 'smartbuffer_SRAM',
                                    'attributes': {
                                        'memory_depth': 65536,
                                        'memory_width': 64,
                                        'n_banks': 32,
                                        'block-size': 8,
                                        'word-bits': 16
                                    }
                                }],
                                'subtree': [{
                                    'name': 'PE[0..167]',
                                    'local': [
                                        {
                                            'name': 'PsumRegFile',
                                            'class': 'regfile',
                                            'attributes': {
                                                'entries': 1,
                                                'instances': 1,
                                                'word-bits': 16,
                                                'block-size': 1
                                            }
                                        },
                                        {
                                            'name': 'WeightRegFile',
                                            'class': 'regfile',
                                            'attributes': {
                                                'entries': 224,
                                                'instances': 1,
                                                'word-bits': 16,
                                                'block-size': 1
                                            }
                                        },
                                        {
                                            'name': 'InputRegFile',
                                            'class': 'regfile',
                                            'attributes': {
                                                'entries': 12,
                                                'instances': 1,
                                                'word-bits': 16,
                                                'block-size': 1
                                            }
                                        },
                                        {
                                            'name': 'MAC',
                                            'class': 'intmac',
                                            'attributes': {
                                                'word-bits': 16
                                            }
                                        }
                                    ]
                                }]
                            }]
                        }]
                    }
                }
                
                problem_config = {
                    'problem': {
                        'shape': {
                            'name': 'cnn-layer',
                            'dimensions': ['R', 'S', 'P', 'Q', 'C', 'K', 'N'],
                            'data-spaces': [
                                {
                                    'name': 'Weights',
                                    'projection': [
                                        [['C']],
                                        [['K']],
                                        [['R']],
                                        [['S']]
                                    ]
                                },
                                {
                                    'name': 'Inputs',
                                    'projection': [
                                        [['N']],
                                        [['C']],
                                        [['P', 'R']],
                                        [['Q', 'S']]
                                    ]
                                },
                                {
                                    'name': 'Outputs',
                                    'projection': [
                                        [['N']],
                                        [['K']],
                                        [['P']],
                                        [['Q']]
                                    ]
                                }
                            ]
                        },
                        'instance': {
                            'R': problem_sizes['R'],
                            'S': problem_sizes['S'],
                            'P': problem_sizes['P'],
                            'Q': problem_sizes['Q'],
                            'C': problem_sizes['C'],
                            'K': problem_sizes['K'],
                            'N': problem_sizes['N']
                        }
                    }
                }
                
                # 保存配置文件
                arch_path = os.path.join(temp_dir, 'arch.yaml')
                problem_path = os.path.join(temp_dir, 'problem.yaml')
                
                with open(arch_path, 'w') as f:
                    yaml.dump(arch_config, f, default_flow_style=False)
                
                with open(problem_path, 'w') as f:
                    yaml.dump(problem_config, f, default_flow_style=False)
                
                # 调试：复制配置文件到当前目录以便检查
                import shutil
                debug_dir = f'./debug_configs_problem_{i+1}'
                os.makedirs(debug_dir, exist_ok=True)
                shutil.copy2(arch_path, os.path.join(debug_dir, 'arch.yaml'))
                shutil.copy2(problem_path, os.path.join(debug_dir, 'problem.yaml'))
                print(f"[DEBUG] 问题 {i+1} 配置文件已复制到 {debug_dir}")
                
                # 生成映射配置
                mapping_path = adapter.convert_phase1_action_to_mapping(
                    action=action,
                    arch_path=arch_path,
                    problem_path=problem_path,
                    output_dir=temp_dir,
                    problem_sizes=problem_sizes
                )
                
                # 调试：复制映射文件
                if os.path.exists(mapping_path):
                    shutil.copy2(mapping_path, os.path.join(debug_dir, "map.yaml"))
                    print(f"[DEBUG] 映射文件已复制: {mapping_path}")
                
                # 运行仿真
                runner = TimeloopRunner(workdir=temp_dir, timeout_seconds=30)
                metrics = runner.run()
                
                print(f"✅ 问题 {i+1} 成功: cycles={metrics.get('cycles', 'N/A')}, energy={metrics.get('energy', 'N/A')}")
                success_count += 1
                
            except Exception as e:
                print(f"❌ 问题 {i+1} 失败: {e}")
    
    print(f"\n📊 总结: {success_count}/{len(problem_sets)} 个问题成功")
    return success_count == len(problem_sets)

if __name__ == "__main__":
    print("=" * 60)
    print("测试映射生成和Timeloop仿真完整流程")
    print("=" * 60)
    
    # 测试基本流程
    basic_success = test_complete_pipeline()
    
    # 测试多个问题
    multiple_success = test_multiple_problems()
    
    print("\n" + "=" * 60)
    print("测试结果总结:")
    print(f"基本流程测试: {'✅ 通过' if basic_success else '❌ 失败'}")
    print(f"多问题测试: {'✅ 通过' if multiple_success else '❌ 失败'}")
    
    if basic_success and multiple_success:
        print("🎉 所有测试通过！映射生成和Timeloop仿真流程正常工作。")
        sys.exit(0)
    else:
        print("💥 部分测试失败，需要进一步调试。")
        sys.exit(1)