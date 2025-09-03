#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最小可运行示例：Timeloop-QGPO集成

这个示例展示了如何使用Soter的deepbench工作负载进行Timeloop-QGPO集成的端到端训练。
包含完整的配置、数据准备、训练和评估流程。

Author: Timeloop-QGPO Integration Team
Date: 2024
"""

import os
import sys
import yaml
import torch
import numpy as np
import logging
from pathlib import Path
from easydict import EasyDict
from datetime import datetime

# 设置Timeloop-v2.0环境变量（基于test_timeloop_integration.py的成功经验）
timeloop_base_path = '/root/Soter_v4/Soter_v4/timeloop-v2.0'
timeloop_bin_dir = f'{timeloop_base_path}/bin'
timeloop_lib_dir = f'{timeloop_base_path}/lib'

# 设置环境变量
env = os.environ.copy()
env['LD_LIBRARY_PATH'] = f"{timeloop_lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
env['PATH'] = f"{timeloop_bin_dir}:{env.get('PATH', '')}"
os.environ.update(env)

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))
sys.path.append('/root/GRL-tensortuing/experiment829')
sys.path.append('/root/Soter')

# 导入集成模块
from timeloop_qgpo_integration.algorithms import TimeloopQGPOAlgorithm
from timeloop_qgpo_integration.data import SoterDatasetProcessor, TimeloopQGPODataset
from timeloop_qgpo_integration.reward import TimeloopRewardCalculator
from timeloop_qgpo_integration.utils import create_optimized_batch_processor

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Soter风格的辅助函数
def _encode_dimension_soter_style(dimension_dict):
    """
    采用Soter的方式编码维度信息
    
    Args:
        dimension_dict: 维度字典，包含N, K, C, P, Q, R, S等
    
    Returns:
        np.ndarray: 编码后的维度向量
    """
    # Soter的质因数列表
    prime_list = [2, 3, 5, 7, 11, 13, 17, 19]
    
    # 提取维度值
    dimensions = ['N', 'K', 'C', 'P', 'Q', 'R', 'S']
    dim_values = [dimension_dict.get(dim, 1) for dim in dimensions]
    
    # 对每个维度进行质因数分解
    encoded_dims = []
    for value in dim_values:
        factorization = _factorize_dimension(value, prime_list)
        encoded_dims.extend(factorization)
    
    return np.array(encoded_dims, dtype=np.float32)


def _factorize_dimension(value, prime_list):
    """
    对维度值进行质因数分解
    
    Args:
        value: 维度值
        prime_list: 质因数列表
    
    Returns:
        list: 质因数分解结果
    """
    factorization = [0] * len(prime_list)
    
    for i, prime in enumerate(prime_list):
        while value % prime == 0:
            factorization[i] += 1
            value //= prime
        if value == 1:
            break
    
    return factorization


def _generate_soter_style_solution(solution_shape, dimension_dict):
    """
    生成Soter风格的解决方案矩阵
    
    Args:
        solution_shape: 解决方案矩阵形状 (num_steps, num_features)
        dimension_dict: 维度字典
    
    Returns:
        np.ndarray: Soter风格的解决方案矩阵
    """
    num_steps, num_features = solution_shape
    solution = np.zeros(solution_shape, dtype=np.float32)
    
    # 填充解决方案矩阵
    for step in range(num_steps):
        # 维度顺序 (第0列)
        solution[step, 0] = step % 7  # 7个维度循环
        
        # tile大小的质因数分解 (第1-8列)
        for i in range(1, min(9, num_features)):
            solution[step, i] = np.random.randint(0, 4)  # 随机质因数指数
        
        # 并行性标志 (第9列)
        if num_features > 9:
            solution[step, 9] = np.random.randint(0, 2)  # 0或1
        
        # 空间tile大小 (第10列)
        if num_features > 10:
            solution[step, 10] = np.random.randint(1, 8)  # 1-7的空间tile
    
    return solution


def _calculate_soter_style_reward(metrics):
    """
    采用Soter的奖励计算方式
    
    Args:
        metrics: 性能指标字典
    
    Returns:
        float: 奖励值
    """
    if isinstance(metrics, dict):
        # 提取关键性能指标
        cycles = metrics.get('cycles', float('inf'))
        energy = metrics.get('energy', float('inf'))
        valid = metrics.get('valid', False)
        
        if not valid or cycles == float('inf') or energy == float('inf'):
            return -1000.0
        
        # 计算EDP (Energy-Delay Product)
        edp = cycles * energy
        
        # 归一化奖励 (越小越好，所以取负数)
        reward = -np.log(edp + 1e-10)
        
        return reward
    else:
        return metrics if isinstance(metrics, (int, float)) else -1000.0


def create_minimal_config():
    """
    创建最小配置用于快速测试和完整功能演示
    
    Returns:
        EasyDict: 配置对象
    """
    config = EasyDict({
        # 基础配置
        'base': {
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'save_dir': './experiments/minimal_timeloop_qgpo',
            'use_wandb': False,
            'project_name': 'timeloop-qgpo-minimal',
            'experiment_name': 'deepbench_minimal'
        },
        
        # 数据集配置（使用与test_timeloop_integration.py相同的成功路径）
        'dataset': {
            'soter_path': '/root/Soter',  # 添加soter_path配置
            'benchmarks_path': '/root/Soter/Benchmarks',  # 添加benchmarks_path配置
            'soter_v4_path': '/root/Soter',  # 使用成功的Soter路径
            'spatial_accelerators_path': '/root/Soter/SpatialAccelerators',  # 使用成功的路径
            'tensor_computations_path': '/root/Soter/Benchmarks',  # 实际的基准测试数据路径
            'workload_name': 'deepbench_workload',  # 使用deepbench工作负载进行测试
            'workload_types': ['deepbench_workload', 'bertlarge_workload'],  # 使用现有的工作负载类型
            'dimension_order': ['N', 'C', 'H', 'W', 'K', 'R', 'S'],
            'train_ratio': 0.8,
            'batch_size': 8,  # 减小batch size以降低复杂度
            'num_workers': 1,  # 减少worker数量
            'normalize': True,
            'cache_processed': True,
            'normalization': {
                'method': 'standard',
                'save_stats': True,
                'stats_file': './experiments/minimal_timeloop_qgpo/normalization_stats.pkl'
            },
            'preprocessing': {
                'normalize': True,
                'align_dimensions': True
            },
            'dimension_alignment': {
                'target_dims': ['N', 'C', 'H', 'W', 'K', 'R', 'S']
            },
            # 添加数据筛选配置
             'data_filtering': {
                 'enable_filtering': True,
                 'compatible_accelerators': ['Simba'],  # 只使用验证过的加速器
                 'max_problem_size': 1024,  # 限制问题规模
                 'exclude_complex_workloads': True,  # 排除复杂工作负载
                 'preferred_workloads': ['deepbench_workload'],  # 优先使用的工作负载
                 'max_files_per_workload': 10  # 限制每个工作负载的文件数量
             }
        },
        
        # Timeloop配置（基于test_timeloop_integration.py的成功配置）
        'timeloop': {
            # 显式指定 timeloop-v2.0 安装位置（用于优先使用该版本的可执行文件与库）
            'timeloop_base_path': '/root/Soter_v4/Soter_v4/timeloop-v2.0',
            'bin_dir': '/root/Soter_v4/Soter_v4/timeloop-v2.0/bin',
            'lib_dir': '/root/Soter_v4/Soter_v4/timeloop-v2.0/lib',
            'accelerators_path': '/root/Soter/SpatialAccelerators',
            'accelerator_type': 'Simba',  # 使用Simba，因为test中验证成功
            'primary_objective': 'edp',   # 使用edp作为主要目标
            'parallel_workers': 1,        # 减少并行工作进程避免复杂性
            'timeout_seconds': 30.0,
            'temp_dir': './temp/timeloop',
            'optimization_objectives': ['cycles', 'energy'],
            'enable_parallel': False,     # 禁用并行以简化调试
            'num_workers': 1,            # 单工作进程
            'enable_cache': True,
            'cache_size': 100,           # 进一步减小缓存
            'enable_persistent_cache': True,
            'cache_dir': './cache/timeloop_minimal',
            'cache_max_size_mb': 50,
            'use_processes': False,
            'timeout': 30.0,
            'enable_monitoring': True,
            'execution': {
                'enable_parallel': False,
                'num_workers': 1,
                'timeout': 30.0
            },
            'output': {
                'save_results': True,
                'output_dir': './timeloop_outputs'
            }
        },
        

        

        # QGPO算法配置
        'qgpo': {
            'diffusion_policy': {
                'hidden_dim': 128,
                'backbone': 'unet',
                'num_layers': 2,
                'num_heads': 4,
                'dropout': 0.1,
                'activation': 'relu',
                'num_timesteps': 50,
                'beta_schedule': 'linear',
                'beta_start': 0.0001,
                'beta_end': 0.02,
                'num_sample_steps': 20,
                'guidance_scale': 1.0,
                'temperature': 1.0  # 添加temperature参数
            },
            'policy': {
                'state_dim': 7,     # 对应维度数量
                'action_dim': 336,  # 修正动作维度: 3*7*16 = 336
                'hidden_dim': 128,  # 减小网络
                'hidden_dims': [128, 128],
                'num_layers': 2,    # 减少层数
                'num_heads': 4,     # 减少注意力头
                'dropout': 0.1,
                'activation': 'relu',
                'num_timesteps': 50,  # 减少时间步数
                'beta_schedule': 'linear',
                'beta_start': 0.0001,
                'beta_end': 0.02,
                'num_sample_steps': 20,
                'guidance_scale': 1.0
            },
            'diffusion_model': {
                'type': 'DiT',
                'hidden_dim': 128,
                'num_layers': 2,
                'num_heads': 4,
                'time_embed_dim': 64
            },
            'q_network': {
                'hidden_dim': 128,  # 减小网络
                'hidden_dims': [128, 128],
                'num_layers': 2,    # 减少层数
                'architecture': 'mlp',
                'activation': 'relu',
                'dropout': 0.1,
                'layer_norm': False,
                'residual': False,
                'use_dueling': False,
                'use_target_network': True,
                'q_network_type': 'single'
            },
            'training': {
                'max_epochs': 5,    # 减少训练轮数用于快速测试
                'num_epochs': 5,
                'batch_size': 16,
                'learning_rate': 1e-4,
                'policy_lr': 1e-4,
                'critic_lr': 3e-4,
                'weight_decay': 1e-5,
                'gamma': 0.99,
                'discount_factor': 0.99,  # 添加discount_factor
                'target_update_tau': 0.005,
                'grad_clip': 1.0,
                'gradient_clip': 1.0,
                'use_bc_loss': True,
                'bc_weight': 0.1,
                'use_lr_scheduler': True,
                'val_interval': 1,   # 每轮都评估
                'save_interval': 2,  # 更频繁保存
                'online_data_interval': 3,
                'online_buffer_size': 500,  # 减小缓冲区
                'max_checkpoints': 3
            },
            'sampling': {
                'num_steps': 50,
                'beta_schedule': 'linear',
                'guidance_scale': 1.0
            }
        },
        
        # 奖励函数配置
        'reward': {
            'timeloop_weight': 0.8,  # Timeloop奖励权重
            'weights': {
                'performance': 0.7,
                'efficiency': 0.2,
                'validity': 0.1,
                'diversity': 0.1
            },
            'performance_weights': {
                'cycles': 0.4,
                'energy': 0.3,
                'edp': 0.3
            },
            'performance_metrics': {
                'cycles_weight': 0.5,
                'energy_weight': 0.3,
                'edp_weight': 0.2
            },
            'validity_penalty': -10.0,
            'penalties': {
                'invalid_mapping': -10.0,
                'overflow': -5.0,
                'timeout': -5.0
            },
            'diversity_bonus': 0.1,
            'diversity_reward': {
                'enable': True,
                'weight': 0.1,
                'history_size': 50  # 减小历史大小
            },
            'diversity': {
                'window_size': 100
            },
            'normalize_rewards': True
        },
        
        # 环境配置
        'env': {
            'state_space': {
                'state_dim': 7,  # N,C,H,W,K,R,S (匹配dimension_order)
                'type': 'continuous',
                'dim': 32,  # 减小状态空间
                'steps_per_level': 8,  # 每层的步数
                'num_buffer_levels': 6,  # 缓冲区层数
                'dimension_size': 7,  # 维度大小 (N,C,H,W,K,R,S)
                'max_prime_factors': 10,  # 最大质因数个数
                'state_bounds': {
                    'low': [1, 1, 1, 1, 1, 1, 1],
                    'high': [64, 512, 224, 224, 512, 7, 7]
                }
            },
            'action_space': {
                'action_dim': 336,  # 修正动作维度: 3*7*16 = 336
                'type': 'continuous',
                'dim': 16,  # 减小动作空间
                'bounds': [-1.0, 1.0],
                'action_bounds': {
                    'low': [1, 1, 1, 1, 1, 1, 1, 1],
                    'high': [16, 16, 64, 64, 64, 64, 64, 64]
                }
            },
            'constraints': {
                'memory_limit': 1e6,
                'compute_limit': 1e9
            },
            'max_episode_length': 100,
            'reward_function': None  # 将在算法中设置
        },
        
        # 环境配置别名（合并Timeloop和QGPO配置）
        'environment': {
            'state_space': {
                'type': 'continuous',
                'dim': 32
            },
            'action_space': {
                'type': 'continuous',
                'dim': 16,
                'bounds': [-1.0, 1.0],
                # Timeloop特定配置
                'num_buffer_levels': 3,
                'steps_per_level': 4,
                'num_primes': 8,
                'action_dim_per_step': 17  # 1 (order) + 8 (temporal) + 8 (spatial)
            },
            'constraints': {
                'memory_limit': 1e6,
                'compute_limit': 1e9,
                # Timeloop特定约束
                'max_tile_size': 1024,
                'max_spatial_tile': 64
            }
        },
        
        # 日志配置
        'logging': {
            'log_level': 'INFO',
            'level': 'INFO',
            'log_interval': 10,
            'save_logs': True,
            'log_dir': './logs',
            'use_wandb': False  # 禁用wandb用于简单测试
        },
        
        # 实验配置
        'experiment': {
            'name': 'minimal_timeloop_qgpo',
            'output_dir': './experiments/minimal_timeloop_qgpo',
            'save_checkpoints': True,
            'checkpoint_interval': 100,
            'log_level': 'INFO',
            'use_wandb': False,
            'project_name': 'timeloop-qgpo-minimal',
            'experiment_name': 'deepbench_minimal',
            'save_interval': 2,
            'eval_interval': 1
        },
        
        # 项目配置
        'project': {
            'output_dir': './experiments/minimal_timeloop_qgpo'
        },
        
        # 奖励配置
        'reward': {
            'weights': {
                'performance': 1.0,
                'validity': 0.1,
                'diversity': 0.05
            },
            'penalties': {
                'invalid_mapping': -10.0,
                'timeout': -5.0,
                'overflow': -3.0
            },
            'performance': {
                'log_transform': True
            }
        },
        
        # 缓存配置
        'cache': {
            'enabled': True,
            'max_size': 500,
            'persistent': True,
            'dir': './cache/minimal',
            'max_size_mb': 100
        },
        
        # 并行配置
        'parallel': {
            'enabled': True,
            'num_workers': 2,
            'use_processes': False
        },
        
        # 监控配置
        'monitoring': {
            'enabled': True
        },
        
        # 项目配置
        'project': {
            'name': 'timeloop_qgpo_minimal',
            'description': 'Minimal example for Timeloop-QGPO integration'
        }
    })
    
    return config


def setup_experiment_dir(save_dir: str):
    """
    设置实验目录
    
    Args:
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 创建子目录
    subdirs = ['checkpoints', 'logs', 'results', 'configs']
    for subdir in subdirs:
        os.makedirs(os.path.join(save_dir, subdir), exist_ok=True)
    
    logger.info(f"Experiment directory setup completed: {save_dir}")


def validate_soter_v4_dataset(spatial_accelerators_path: str, tensor_computations_path: str, workload_types: list, config: EasyDict = None):
    """
    验证Soter v4数据集并筛选兼容的数据
    
    Args:
        spatial_accelerators_path: 空间加速器路径
        tensor_computations_path: 张量计算路径
        workload_types: 工作负载类型
        config: 配置对象，包含数据筛选设置
    
    Returns:
        bool: 验证结果
    """
    # 检查SpatialAccelerators目录
    if not os.path.exists(spatial_accelerators_path):
        logger.error(f"SpatialAccelerators path not found: {spatial_accelerators_path}")
        return False
    
    # 获取数据筛选配置
    data_filtering = config.dataset.data_filtering if config else {}
    enable_filtering = data_filtering.get('enable_filtering', False)
    compatible_accelerators = data_filtering.get('compatible_accelerators', [])
    
    # 检查是否有兼容的加速器配置
    accelerator_found = False
    valid_accelerators = []
    
    for accelerator_dir in Path(spatial_accelerators_path).iterdir():
        if accelerator_dir.is_dir():
            accelerator_name = accelerator_dir.name
            
            # 如果启用筛选，只检查兼容的加速器
            if enable_filtering and compatible_accelerators:
                if accelerator_name not in compatible_accelerators:
                    logger.info(f"Skipping accelerator {accelerator_name} (not in compatible list)")
                    continue
            
            # 直接检查加速器目录下的配置文件（不需要in_config子目录）
            arch_files = ['arch.yaml', 'arch_pe.yaml', 'eyeriss.yaml', 'tensorcore.yaml']
            arch_found = False
            for arch_file in arch_files:
                arch_path = accelerator_dir / arch_file
                if arch_path.exists():
                    arch_found = True
                    break
            
            mapspace_path = accelerator_dir / 'mapspace.yaml'
            
            if arch_found and mapspace_path.exists():
                accelerator_found = True
                valid_accelerators.append(accelerator_name)
                logger.info(f"Found valid accelerator: {accelerator_name}")
    
    if not accelerator_found:
        logger.error("No valid accelerator configurations found")
        return False
    
    # 检查基准测试目录（Benchmarks）
    if os.path.exists(tensor_computations_path):
        # 检查工作负载并进行筛选
        workload_found = False
        valid_workloads = []
        
        # 获取筛选配置
        preferred_workloads = data_filtering.get('preferred_workloads', [])
        max_files_per_workload = data_filtering.get('max_files_per_workload', 50)
        exclude_complex = data_filtering.get('exclude_complex_workloads', True)
        
        for workload in workload_types:
            workload_path = os.path.join(tensor_computations_path, workload)
            if os.path.exists(workload_path):
                # 检查是否有相关文件
                yaml_files = list(Path(workload_path).glob("*.yaml"))
                
                if yaml_files:
                    # 如果启用筛选，限制文件数量
                    if enable_filtering:
                        # 优先选择preferred workloads
                        if preferred_workloads and workload in preferred_workloads:
                            # 对于优选工作负载，选择较少的文件进行测试
                            selected_files = yaml_files[:max_files_per_workload]
                            logger.info(f"Selected {len(selected_files)} files from preferred workload: {workload}")
                        elif exclude_complex:
                            # 排除复杂工作负载，只选择简单的文件
                            simple_files = [f for f in yaml_files if any(keyword in f.name.lower() 
                                          for keyword in ['vision', 'ocr', 'face', 'simple'])]
                            selected_files = simple_files[:max_files_per_workload] if simple_files else yaml_files[:5]
                            logger.info(f"Selected {len(selected_files)} simple files from workload: {workload}")
                        else:
                            selected_files = yaml_files[:max_files_per_workload]
                    else:
                        selected_files = yaml_files
                    
                    if selected_files:
                        workload_found = True
                        valid_workloads.append({
                            'name': workload,
                            'path': workload_path,
                            'files': len(selected_files),
                            'total_files': len(yaml_files)
                        })
                        logger.info(f"Found workload: {workload} with {len(selected_files)}/{len(yaml_files)} files")
        
        if workload_found:
            logger.info(f"Valid workloads found: {[w['name'] for w in valid_workloads]}")
        else:
            logger.warning(f"No workloads found, will use Timeloop built-in problems")
    else:
        logger.warning(f"Benchmarks path not found: {tensor_computations_path}, will use Timeloop built-in problems")
    
    logger.info(f"Dataset validation passed with accelerators: {valid_accelerators}")
    return True


def validate_timeloop_setup(accelerator_path: str):
    """
    验证Timeloop设置
    
    Args:
        accelerator_path: 加速器路径
    
    Returns:
        bool: 验证结果
    """
    if not os.path.exists(accelerator_path):
        logger.error(f"Accelerator path not found: {accelerator_path}")
        return False
    
    # 直接在加速器目录下检查配置文件（不需要in_config子目录）
    # 检查必要的配置文件，支持不同的架构文件名
    arch_files = ['arch.yaml', 'arch_pe.yaml', 'eyeriss.yaml', 'tensorcore.yaml']
    arch_found = False
    for arch_file in arch_files:
        arch_path = os.path.join(accelerator_path, arch_file)
        if os.path.exists(arch_path):
            arch_found = True
            logger.info(f"Found architecture file: {arch_path}")
            break
    
    if not arch_found:
        logger.error(f"No architecture file found in {accelerator_path}. Checked: {arch_files}")
        return False
    
    # 检查 mapspace.yaml
    mapspace_path = os.path.join(accelerator_path, 'mapspace.yaml')
    if not os.path.exists(mapspace_path):
        logger.error(f"Required file not found: {mapspace_path}")
        return False
    
    logger.info("Timeloop setup validation passed")
    return True


def filter_compatible_data(config: EasyDict):
    """
    筛选兼容的数据，排除可能导致问题的数据
    
    Args:
        config: 配置对象
    
    Returns:
        dict: 筛选后的数据信息
    """
    data_filtering = config.dataset.data_filtering
    compatible_data = {
        'accelerators': [],
        'workloads': [],
        'problems': []
    }
    
    # 筛选兼容的加速器
    if data_filtering.get('enable_filtering', False):
        compatible_accelerators = data_filtering.get('compatible_accelerators', [])
        spatial_accelerators_path = config.dataset.spatial_accelerators_path
        
        for accelerator_name in compatible_accelerators:
            accelerator_path = os.path.join(spatial_accelerators_path, accelerator_name)
            if os.path.exists(accelerator_path):
                # 检查是否有必要的配置文件
                arch_files = ['arch.yaml', 'arch_pe.yaml', 'eyeriss.yaml', 'tensorcore.yaml']
                arch_found = any(os.path.exists(os.path.join(accelerator_path, f)) for f in arch_files)
                mapspace_exists = os.path.exists(os.path.join(accelerator_path, 'mapspace.yaml'))
                
                if arch_found and mapspace_exists:
                    compatible_data['accelerators'].append(accelerator_name)
                    logger.info(f"Added compatible accelerator: {accelerator_name}")
    
    # 使用简单的内置问题定义，避免复杂的外部数据
    if data_filtering.get('exclude_complex_workloads', True):
        # 定义简单的测试问题
        simple_problems = [
            {
                'name': 'simple_conv_2d',
                'type': 'conv2d',
                'dimensions': {'N': 1, 'C': 3, 'H': 32, 'W': 32, 'K': 16, 'R': 3, 'S': 3}
            },
            {
                'name': 'basic_matmul',
                'type': 'matmul',
                'dimensions': {'M': 64, 'N': 64, 'K': 64}
            }
        ]
        compatible_data['problems'] = simple_problems
        logger.info(f"Using {len(simple_problems)} simple built-in problems")
    
    return compatible_data


def run_data_preprocessing_test(config: EasyDict):
    """
    运行数据预处理测试，采用Soter的状态表示方式
    
    Args:
        config: 配置对象
    
    Returns:
        bool: 测试结果
    """
    try:
        logger.info("Testing data preprocessing with Soter-style state representation...")
        
        # 筛选兼容的数据
        compatible_data = filter_compatible_data(config)
        
        if not compatible_data['accelerators']:
            logger.error("No compatible accelerators found")
            return False
        
        if not compatible_data['problems']:
            logger.error("No compatible problems found")
            return False
        
        # 更新配置以使用筛选后的兼容数据
        filtered_config = EasyDict(config.copy())
        filtered_config.dataset.compatible_accelerators = compatible_data['accelerators']
        filtered_config.dataset.compatible_problems = compatible_data['problems']
        
        # 创建Soter数据处理器
        data_processor = SoterDatasetProcessor(filtered_config)
        
        # 测试Soter风格的状态编码
        test_dimension = {'N': 1, 'K': 64, 'C': 3, 'P': 32, 'Q': 32, 'R': 3, 'S': 3}
        soter_state = _encode_dimension_soter_style(test_dimension)
        logger.info(f"Soter-style state encoding shape: {soter_state.shape}")
        
        # 处理工作负载数据（限制样本数量用于快速测试）
        dimensions, configs, names = data_processor.process_workload('deepbench_workload', max_layers=10)
        
        # 创建数据集
        dataset = TimeloopQGPODataset(dimensions, configs, names)
        
        logger.info(f"Created dataset with {len(dataset)} samples")
        
        if len(dataset) == 0:
            logger.error("No samples created from dataset")
            return False
        
        # 测试数据加载
        sample = dataset[0]
        logger.info(f"Sample data shapes: dimensions={sample['dimensions'].shape}, name={sample['name']}")
        logger.info(f"Sample config keys: {list(sample['config'].keys()) if sample['config'] else 'No config'}")
        
        # 测试样本信息
        logger.info(f"Sample name: {sample['name']}, dimensions shape: {sample['dimensions'].shape}")
        
        logger.info(f"Data preprocessing test passed with {len(compatible_data['accelerators'])} accelerators and {len(compatible_data['problems'])} problems")
        return True
        
    except Exception as e:
        import traceback
        logger.error(f"Data preprocessing test failed: {e}")
        logger.error(f"Full traceback: {traceback.format_exc()}")
        return False


def run_timeloop_reward_test(config: EasyDict):
    """
    运行Timeloop奖励测试，采用Soter的奖励计算方式
    
    Args:
        config: 配置对象
    
    Returns:
        bool: 测试结果
    """
    try:
        logger.info("Testing Timeloop reward calculation with Soter-style approach...")
        
        # 创建奖励计算器
        # 将EasyDict转换为普通字典
        config_dict = config.to_dict() if hasattr(config, 'to_dict') else dict(config)
        
        reward_calculator = TimeloopRewardCalculator(config_dict)
        
        # 创建测试数据 - 采用Soter的维度表示方式
        test_dimension = {'N': 1, 'K': 64, 'C': 3, 'P': 32, 'Q': 32, 'R': 3, 'S': 3}
        test_layer_config = _encode_dimension_soter_style(test_dimension)
        logger.info(f"Soter-style layer config shape: {test_layer_config.shape}")
        
        # 生成Soter风格的动作 - 解决方案矩阵格式
        num_buffer_levels = 3
        steps_per_level = 7
        num_primes = 8
        solution_shape = (num_buffer_levels * steps_per_level, num_primes + 3)
        test_solution = _generate_soter_style_solution(solution_shape, test_dimension)
        logger.info(f"Generated Soter-style solution shape: {test_solution.shape}")
        
        # 将解决方案转换为动作向量
        test_mapping_action = test_solution.flatten()
        logger.info(f"Flattened action shape: {test_mapping_action.shape}")
        
        # 编码动作为程序矩阵（采用Soter的方式）
        program = reward_calculator.encode_action_to_program(
            test_mapping_action, test_layer_config
        )
        
        # 运行Timeloop仿真获取性能指标
        metrics = reward_calculator.run_timeloop_simulation(
            program, test_layer_config
        )
        
        # 采用Soter的奖励计算方式
        reward = _calculate_soter_style_reward(metrics)
        
        logger.info(f"Soter-style reward: {reward}")
        
        if reward is None or np.isnan(reward):
            logger.error("Invalid reward calculated")
            return False
        
        return True
        
    except Exception as e:
        logger.error(f"Timeloop reward test failed: {e}")
        return False


def run_minimal_training(config: EasyDict):
    """
    运行最小训练示例
    
    Args:
        config: 配置对象
    
    Returns:
        bool: 训练结果
    """
    try:
        logger.info("Starting minimal training...")
        
        # 创建算法实例
        algorithm = TimeloopQGPOAlgorithm(config)
        
        # 运行训练
        algorithm.train(num_epochs=config.qgpo.training.max_epochs)
        
        logger.info("Minimal training completed successfully")
        return True
        
    except Exception as e:
        import traceback
        logger.error(f"Minimal training failed: {e}")
        logger.error(f"Full traceback: {traceback.format_exc()}")
        return False


def test_timeloop_executable():
    """
    测试Timeloop可执行文件是否正常工作（基于test_timeloop_integration.py）
    """
    logger.info("Testing Timeloop-v2.0 executable...")
    
    import subprocess
    
    # Timeloop-v2.0 路径配置
    timeloop_base_path = '/root/Soter_v4/Soter_v4/timeloop-v2.0'
    timeloop_bin_dir = f'{timeloop_base_path}/bin'
    timeloop_lib_dir = f'{timeloop_base_path}/lib'
    
    # 检查可执行文件是否存在
    timeloop_model_path = Path(timeloop_bin_dir) / 'timeloop-model'
    if not timeloop_model_path.exists():
        logger.error(f"timeloop-model not found at {timeloop_model_path}")
        return False
    
    # 设置环境变量
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = f"{timeloop_lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    env['PATH'] = f"{timeloop_bin_dir}:{env.get('PATH', '')}"
    
    # 测试配置文件路径
    config_dir = Path(timeloop_base_path) / 'configs' / 'model'
    sample_config = config_dir / 'sample.cfg'
    
    if not sample_config.exists():
        logger.error(f"Sample config not found at {sample_config}")
        return False
    
    try:
        # 运行 timeloop-model 测试
        logger.info(f"Running: {timeloop_model_path} {sample_config}")
        result = subprocess.run(
            [str(timeloop_model_path), str(sample_config)],
            cwd=str(config_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode == 0:
            logger.info("✅ Timeloop-v2.0 executable test passed")
            logger.info(f"Output: {result.stdout[:200]}...")  # 显示前200个字符
            return True
        else:
            logger.error(f"❌ Timeloop-v2.0 executable test failed with return code {result.returncode}")
            logger.error(f"Error: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        logger.error("❌ Timeloop-v2.0 executable test timed out")
        return False
    except Exception as e:
        logger.error(f"❌ Timeloop-v2.0 executable test failed: {e}")
        return False


def main():
    """
    主函数
    """
    logger.info("Starting Timeloop-QGPO minimal example...")
    
    # 首先测试Timeloop可执行文件
    if not test_timeloop_executable():
        logger.error("Timeloop executable test failed")
        return False
    
    # 创建配置
    config = create_minimal_config()
    
    # 设置实验目录
    setup_experiment_dir(config.base.save_dir)
    
    # 保存配置
    config_path = os.path.join(config.base.save_dir, 'configs', 'config.yaml')
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    logger.info(f"Configuration saved to {config_path}")
    
    # 验证环境
    logger.info("Validating environment...")
    
    if not validate_soter_v4_dataset(config.dataset.spatial_accelerators_path, config.dataset.tensor_computations_path, config.dataset.workload_types, config):
        logger.error("Soter v4 dataset validation failed")
        return False
    
    if not validate_timeloop_setup(config.timeloop.accelerators_path + '/' + config.timeloop.accelerator_type):
        logger.error("Timeloop setup validation failed")
        return False
    
    # 运行测试
    logger.info("Running component tests...")
    
    if not run_data_preprocessing_test(config):
        logger.error("Data preprocessing test failed")
        return False
    
    if not run_timeloop_reward_test(config):
        logger.error("Timeloop reward test failed")
        return False
    
    # 运行最小训练
    logger.info("Running minimal training...")
    
    if not run_minimal_training(config):
        logger.error("Minimal training failed")
        return False
    
    logger.info("Timeloop-QGPO minimal example completed successfully!")
    return True


if __name__ == '__main__':
    success = main()
    if success:
        print("\n✅ Minimal example completed successfully!")
        print("\n📊 Check the results in: ./experiments/minimal_timeloop_qgpo")
        print("\n🚀 You can now run the full training with more epochs and data.")
    else:
        print("\n❌ Minimal example failed. Please check the logs for details.")
        sys.exit(1)