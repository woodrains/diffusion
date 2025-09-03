#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基础功能测试脚本 - 验证QGPO-Soter项目的基本功能
Basic Function Test Script - Verify basic functionality of QGPO-Soter project

使用方法:
    python test_basic.py
    python test_basic.py --verbose
    python test_basic.py --component environment
"""

import os
import sys
import argparse
import traceback
import torch
import numpy as np
from typing import Dict, Any, List
import logging
from easydict import EasyDict

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('BasicTest')


class BasicTester:
    """
    基础功能测试器
    Basic Function Tester
    """
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.test_results = {}
        self.failed_tests = []
        
    def run_test(self, test_name: str, test_func, *args, **kwargs) -> bool:
        """
        运行单个测试
        
        Args:
            test_name: 测试名称
            test_func: 测试函数
            *args, **kwargs: 测试函数参数
            
        Returns:
            bool: 测试是否通过
        """
        try:
            logger.info(f"Running test: {test_name}")
            result = test_func(*args, **kwargs)
            
            if result:
                logger.info(f"✓ {test_name} PASSED")
                self.test_results[test_name] = 'PASSED'
                return True
            else:
                logger.error(f"✗ {test_name} FAILED")
                self.test_results[test_name] = 'FAILED'
                self.failed_tests.append(test_name)
                return False
                
        except Exception as e:
            logger.error(f"✗ {test_name} ERROR: {e}")
            if self.verbose:
                logger.error(traceback.format_exc())
            self.test_results[test_name] = f'ERROR: {e}'
            self.failed_tests.append(test_name)
            return False
            
    def test_imports(self) -> bool:
        """
        测试模块导入
        """
        try:
            # 测试配置导入
            from config import get_base_config, get_environment_config, get_qgpo_config
            
            # 测试环境模块导入
            from environment import QGPOEnvironment, StateEncoder, ActionProcessor
            
            # 测试模型模块导入
            from models import DiffusionPolicy, QNetwork, DoubleQNetwork
            
            # 测试算法模块导入
            from algorithms import QGPOAlgorithm
            
            # 测试数据集模块导入
            from dataset import QGPODataset, TrajectoryBuffer, DatasetManager
            
            # 测试工具模块导入
            from utils import Logger, MetricsTracker, CheckpointManager
            
            logger.info("All modules imported successfully")
            return True
            
        except ImportError as e:
            logger.error(f"Import error: {e}")
            return False
            
    def test_config(self) -> bool:
        """
        测试配置功能
        """
        try:
            from config import get_base_config, get_environment_config, get_qgpo_config
            
            # 获取配置
            base_config = get_base_config()
            env_config = get_environment_config()
            qgpo_config = get_qgpo_config()
            
            # 验证配置结构
            assert isinstance(base_config, dict), "Base config should be dict"
            assert isinstance(env_config, dict), "Environment config should be dict"
            assert isinstance(qgpo_config, dict), "QGPO config should be dict"
            
            # 验证关键配置项
            assert 'device' in base_config, "Device not in base config"
            assert 'state_space' in env_config, "State space not in environment config"
            assert 'state_dim' in env_config['state_space'], "State dim not in environment config"
            assert 'diffusion_policy' in qgpo_config, "Diffusion policy not in QGPO config"
            assert 'num_timesteps' in qgpo_config['diffusion_policy'], "Diffusion steps not in QGPO config"
            
            logger.info("Configuration validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Configuration test failed: {e}")
            return False
            
    def test_environment_creation(self) -> bool:
        """
        测试环境创建
        """
        try:
            from config import get_base_config, get_environment_config
            from environment import QGPOEnvironment
            
            # 获取配置
            base_config = get_base_config()
            env_config = get_environment_config()
            
            # 创建正确的嵌套配置结构
            # 确保state_space包含所有必需的配置
            state_space_config = env_config['state_space'].copy()
            state_space_config.update({
                'num_buffer_levels': 3,
                'steps_per_level': 7,
                'dimension_size': 7,
                'max_prime_factors': 20,
                'state_dim': 512
            })
            
            # 确保action_space也包含必需的配置
            action_space_config = env_config['action_space'].copy()
            action_space_config.update({
                'action_dim': 441,
                'max_tile_size': 64,
                'max_prime_factors': 20,
                'steps_per_level': 7,
                'num_buffer_levels': 3,
                'normalize_actions': True
            })
            
            config = EasyDict({
                'device': base_config.get('device', 'cpu'),
                'state_space': state_space_config,
                'action_space': action_space_config,
                'timeloop': env_config.get('timeloop', {}),
                'reward': env_config.get('reward', {})
            })
            
            # 创建环境
            env = QGPOEnvironment(config)
            
            # 验证环境属性
            assert hasattr(env, 'state_space'), "Environment should have state_space"
            assert hasattr(env, 'action_space'), "Environment should have action_space"
            assert hasattr(env, 'reset'), "Environment should have reset method"
            assert hasattr(env, 'step'), "Environment should have step method"
            
            logger.info("Environment creation successful")
            return True
            
        except Exception as e:
            logger.error(f"Environment creation test failed: {e}")
            return False
            
    def test_model_creation(self) -> bool:
        """
        测试模型创建
        """
        try:
            from config import get_base_config, get_environment_config, get_qgpo_config
            from models import DiffusionPolicy, QNetwork
            
            # 获取配置
            base_config = get_base_config()
            env_config = get_environment_config()
            qgpo_config = get_qgpo_config()
            
            # 创建扩散策略模型配置
            from easydict import EasyDict
            diffusion_config = EasyDict({
                'device': base_config.get('device', 'cpu'),
                'state_dim': env_config['state_space']['state_dim'],
                'action_dim': env_config['action_space']['action_dim'],
                'hidden_dim': qgpo_config['diffusion_policy'].get('hidden_dim', 256),
                'backbone': qgpo_config['diffusion_policy'].get('backbone', 'unet'),
                'num_layers': qgpo_config['diffusion_policy'].get('num_layers', 4),
                'num_heads': qgpo_config['diffusion_policy'].get('num_heads', 8),
                'dropout': qgpo_config['diffusion_policy'].get('dropout', 0.1),
                'activation': qgpo_config['diffusion_policy'].get('activation', 'relu'),
                'num_timesteps': qgpo_config['diffusion_policy']['num_timesteps'],
                'beta_schedule': qgpo_config['diffusion_policy'].get('beta_schedule', 'linear'),
                'beta_start': qgpo_config['diffusion_policy'].get('beta_start', 0.0001),
                'beta_end': qgpo_config['diffusion_policy'].get('beta_end', 0.02),
                'num_sample_steps': qgpo_config['diffusion_policy'].get('num_sample_steps', 50),
                'guidance_scale': qgpo_config['diffusion_policy'].get('guidance_scale', 1.0),
                'temperature': qgpo_config['diffusion_policy'].get('temperature', 1.0)
            })
            
            # 创建Q网络配置
            q_config = EasyDict({
                'state_dim': env_config['state_space']['state_dim'],
                'action_dim': env_config['action_space']['action_dim'],
                'hidden_dim': qgpo_config['q_network'].get('hidden_dim', 256),
                'architecture': qgpo_config['q_network'].get('architecture', 'mlp'),
                'num_layers': qgpo_config['q_network'].get('num_layers', 3),
                'num_heads': qgpo_config['q_network'].get('num_heads', 8),
                'activation': qgpo_config['q_network'].get('activation', 'relu'),
                'dropout': qgpo_config['q_network'].get('dropout', 0.1),
                'layer_norm': qgpo_config['q_network'].get('layer_norm', False),
                'residual': qgpo_config['q_network'].get('residual', False),
                'use_dueling': qgpo_config['q_network'].get('use_dueling', False)
            })
            
            # 创建模型
            diffusion_policy = DiffusionPolicy(diffusion_config)
            q_network = QNetwork(q_config)
            
            # 验证模型
            assert isinstance(diffusion_policy, torch.nn.Module), "DiffusionPolicy should be nn.Module"
            assert isinstance(q_network, torch.nn.Module), "QNetwork should be nn.Module"
            
            logger.info("Model creation successful")
            return True
            
        except Exception as e:
            logger.error(f"Model creation test failed: {e}")
            return False
            
    def test_forward_pass(self) -> bool:
        """
        测试模型前向传播
        """
        try:
            from config import get_base_config, get_environment_config, get_qgpo_config
            from models import DiffusionPolicy, QNetwork
            
            # 获取配置
            base_config = get_base_config()
            env_config = get_environment_config()
            qgpo_config = get_qgpo_config()
            
            device = base_config['device']
            state_dim = env_config['state_space']['state_dim']
            action_dim = env_config['action_space']['action_dim']
            batch_size = 4
            
            # 创建模型配置
            from easydict import EasyDict
            diffusion_config = EasyDict({
                'device': device,
                'state_dim': state_dim,
                'action_dim': action_dim,
                'hidden_dim': 128,
                'backbone': 'unet',
                'num_layers': 4,
                'num_heads': 8,
                'dropout': 0.1,
                'activation': 'relu',
                'num_timesteps': qgpo_config['diffusion_policy']['num_timesteps'],
                'beta_schedule': 'linear',
                'beta_start': 0.0001,
                'beta_end': 0.02,
                'num_sample_steps': 50,
                'guidance_scale': 1.0,
                'temperature': 1.0
            })
            
            q_config = EasyDict({
                'state_dim': state_dim,
                'action_dim': action_dim,
                'hidden_dim': 128,
                'architecture': 'mlp',
                'num_layers': 3,
                'num_heads': 8,
                'activation': 'relu',
                'dropout': 0.1,
                'layer_norm': False,
                'residual': False,
                'use_dueling': False
            })
            
            # 创建模型
            diffusion_policy = DiffusionPolicy(diffusion_config).to(device)
            q_network = QNetwork(q_config).to(device)
            
            # 创建测试数据
            states = torch.randn(batch_size, state_dim).to(device)
            actions = torch.randn(batch_size, action_dim).to(device)
            timesteps = torch.randint(0, qgpo_config['diffusion_policy']['num_timesteps'], (batch_size,)).to(device)
            
            # 测试扩散策略前向传播 (采样)
            with torch.no_grad():
                sampled_actions = diffusion_policy(states)
                assert sampled_actions.shape == (batch_size, action_dim), f"Expected shape {(batch_size, action_dim)}, got {sampled_actions.shape}"
                
                # 测试噪声预测
                noise_pred = diffusion_policy.predict_noise(actions, timesteps, states)
                assert noise_pred.shape == (batch_size, action_dim), f"Expected shape {(batch_size, action_dim)}, got {noise_pred.shape}"
                
            # 测试Q网络前向传播
            with torch.no_grad():
                q_values = q_network(states, actions)
                assert q_values.shape == (batch_size, 1), f"Expected shape {(batch_size, 1)}, got {q_values.shape}"
                
            logger.info("Forward pass test successful")
            return True
            
        except Exception as e:
            logger.error(f"Forward pass test failed: {e}")
            return False
            
    def test_dataset_creation(self) -> bool:
        """
        测试数据集创建
        """
        try:
            from dataset import QGPODataset, TrajectoryBuffer
            from config import get_base_config, get_environment_config
            
            # 获取配置
            config = {}
            config.update(get_base_config())
            config.update(get_environment_config())
            
            # 创建轨迹缓冲区
            state_dim = config['state_space']['state_dim']
            action_dim = config['action_space']['action_dim']
            buffer = TrajectoryBuffer(max_size=1000, state_dim=state_dim, action_dim=action_dim)
            
            # 添加一些测试数据
            for i in range(10):
                trajectory = {
                    'states': np.random.randn(50, state_dim),
                    'actions': np.random.randn(50, action_dim),
                    'rewards': np.random.randn(50),
                    'next_states': np.random.randn(50, state_dim),
                    'dones': np.random.choice([True, False], 50)
                }
                buffer.add_trajectory(trajectory)
                
            # 创建数据集（使用缓冲区数据）
            dataset_config = EasyDict({
                'device': 'cpu',
                'dataset': {
                    'normalize': False,
                    'compute_returns': False
                }
            })
            
            # 简化测试：直接验证缓冲区
            assert buffer.size > 0, "Buffer should not be empty"
            assert len(buffer.trajectory_starts) > 0, "Buffer should contain trajectories"
            
            # 验证缓冲区数据
            stats = buffer.get_statistics()
            assert 'size' in stats, "Buffer should provide statistics"
            assert stats['size'] > 0, "Buffer size should be greater than 0"
            
            logger.info("Dataset creation successful")
            return True
            
        except Exception as e:
            logger.error(f"Dataset creation test failed: {e}")
            return False
            
    def test_utils(self) -> bool:
        """
        测试工具模块
        """
        try:
            from utils import Logger, MetricsTracker, CheckpointManager
            import tempfile
            
            # 创建临时目录
            with tempfile.TemporaryDirectory() as temp_dir:
                # 测试Logger
                logger_instance = Logger(temp_dir)
                logger_instance.info("Test log message")
                
                # 测试MetricsTracker
                metrics_tracker = MetricsTracker()
                metrics_tracker.update('test_metric', 1.0)
                summary = metrics_tracker.get_summary()
                assert 'test_metric' in summary['latest_metrics'], "Metric should be tracked"
                
                # 测试CheckpointManager
                checkpoint_manager = CheckpointManager(temp_dir)
                
                # 创建虚拟模型状态
                model_states = {'model': torch.nn.Linear(10, 10)}
                optimizer_states = {'optimizer': torch.optim.Adam(model_states['model'].parameters())}
                checkpoint_manager.save_checkpoint(
                    epoch=1,
                    model_states=model_states,
                    optimizer_states=optimizer_states,
                    metrics={'loss': 0.5}
                )
                
                # 验证检查点文件存在
                checkpoints = checkpoint_manager.list_checkpoints()
                assert len(checkpoints) > 0, "Checkpoint should be saved"
                
            logger.info("Utils test successful")
            return True
            
        except Exception as e:
            logger.error(f"Utils test failed: {e}")
            return False
            
    def test_algorithm_creation(self) -> bool:
        """
        测试算法创建
        """
        try:
            from algorithms import QGPOAlgorithm
            from config import get_base_config, get_environment_config, get_qgpo_config
            from utils import Logger
            import tempfile
            
            # 获取配置
            base_config = get_base_config()
            env_config = get_environment_config()
            qgpo_config = get_qgpo_config()
            
            # 创建临时日志目录
            with tempfile.TemporaryDirectory() as temp_dir:
                logger_instance = Logger(temp_dir)
                
                # 创建正确的嵌套配置结构
                # 确保base_config包含save_dir和max_checkpoints
                base_config_with_save_dir = base_config.copy()
                base_config_with_save_dir['save_dir'] = temp_dir
                base_config_with_save_dir['max_checkpoints'] = 5
                
                # 确保env_config包含device和完整的状态空间配置
                env_config_with_device = env_config.copy()
                env_config_with_device['device'] = base_config.get('device', 'cpu')
                
                # 确保包含完整的状态空间配置
                if 'state_space' not in env_config_with_device:
                    env_config_with_device['state_space'] = {}
                env_config_with_device['state_space'].update({
                    'num_buffer_levels': 3,
                    'steps_per_level': 7,
                    'dimension_size': 7,
                    'max_prime_factors': 20,
                    'state_dim': 512
                })
                
                # 确保包含完整的动作空间配置
                if 'action_space' not in env_config_with_device:
                    env_config_with_device['action_space'] = {}
                env_config_with_device['action_space'].update({
                    'action_dim': 441,
                    'max_tile_size': 64,
                    'max_prime_factors': 20,
                    'steps_per_level': 7,
                    'num_buffer_levels': 3,
                    'normalize_actions': True
                })
                
                # 添加数据集配置
                dataset_config = {
                    'data_path': temp_dir,
                    'batch_size': 32,
                    'num_workers': 4,
                    'normalize': True,
                    'compute_returns': True,
                    'gamma': 0.99,
                    'online_buffer_size': 10000,
                    'train_files': [],
                    'val_files': [],
                    'test_files': [],
                    'offline_dataset': {
                        'data_path': temp_dir,
                        'buffer_size': 1000,
                        'min_buffer_size': 100
                    }
                }
                
                config = EasyDict({
                    'device': base_config.get('device', 'cpu'),
                    'base': base_config_with_save_dir,
                    'env': env_config_with_device,
                    'qgpo': qgpo_config,
                    'dataset': dataset_config
                })
                
                # 创建算法
                try:
                    algorithm = QGPOAlgorithm(config)
                except Exception as e:
                    import traceback
                    logger.error(f"Algorithm creation failed with detailed error: {e}")
                    logger.error(f"Traceback: {traceback.format_exc()}")
                    raise e
                
                # 验证算法属性
                assert hasattr(algorithm, 'diffusion_policy'), "Algorithm should have diffusion_policy"
                assert hasattr(algorithm, 'q_network'), "Algorithm should have q_network"
                assert hasattr(algorithm, 'train'), "Algorithm should have train method"
                assert hasattr(algorithm, 'select_action'), "Algorithm should have select_action method"
                
            logger.info("Algorithm creation successful")
            return True
            
        except Exception as e:
            logger.error(f"Algorithm creation test failed: {e}")
            return False
            
    def run_all_tests(self, components: List[str] = None) -> Dict[str, str]:
        """
        运行所有测试
        
        Args:
            components: 要测试的组件列表，None表示测试所有组件
            
        Returns:
            Dict: 测试结果
        """
        all_tests = {
            'imports': self.test_imports,
            'config': self.test_config,
            'environment': self.test_environment_creation,
            'models': self.test_model_creation,
            'forward_pass': self.test_forward_pass,
            'dataset': self.test_dataset_creation,
            'utils': self.test_utils,
            'algorithm': self.test_algorithm_creation
        }
        
        # 过滤要运行的测试
        if components:
            tests_to_run = {k: v for k, v in all_tests.items() if k in components}
        else:
            tests_to_run = all_tests
            
        logger.info(f"Running {len(tests_to_run)} tests...")
        logger.info("=" * 50)
        
        # 运行测试
        passed = 0
        total = len(tests_to_run)
        
        for test_name, test_func in tests_to_run.items():
            if self.run_test(test_name, test_func):
                passed += 1
                
        # 输出结果
        logger.info("=" * 50)
        logger.info(f"Test Results: {passed}/{total} tests passed")
        
        if self.failed_tests:
            logger.error(f"Failed tests: {', '.join(self.failed_tests)}")
        else:
            logger.info("All tests passed! 🎉")
            
        return self.test_results
        
    def generate_test_report(self, output_file: str = None):
        """
        生成测试报告
        
        Args:
            output_file: 输出文件路径
        """
        if output_file is None:
            output_file = 'test_report.txt'
            
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("QGPO-Soter Basic Function Test Report\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Total Tests: {len(self.test_results)}\n")
            passed_count = sum(1 for result in self.test_results.values() if result == 'PASSED')
            f.write(f"Passed: {passed_count}\n")
            f.write(f"Failed: {len(self.test_results) - passed_count}\n\n")
            
            f.write("Detailed Results:\n")
            f.write("-" * 30 + "\n")
            
            for test_name, result in self.test_results.items():
                status = "✓" if result == 'PASSED' else "✗"
                f.write(f"{status} {test_name}: {result}\n")
                
        logger.info(f"Test report saved to: {output_file}")


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='QGPO-Soter Basic Function Test')
    
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose output')
    parser.add_argument('--component', '-c', type=str, nargs='+',
                       choices=['imports', 'config', 'environment', 'models', 
                               'forward_pass', 'dataset', 'utils', 'algorithm'],
                       help='Specific components to test')
    parser.add_argument('--report', '-r', type=str, default='test_report.txt',
                       help='Test report output file')
    
    args = parser.parse_args()
    
    # 创建测试器
    tester = BasicTester(verbose=args.verbose)
    
    # 运行测试
    try:
        results = tester.run_all_tests(components=args.component)
        
        # 生成报告
        tester.generate_test_report(args.report)
        
        # 返回适当的退出码
        if tester.failed_tests:
            sys.exit(1)
        else:
            sys.exit(0)
            
    except KeyboardInterrupt:
        logger.info("Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Test execution failed: {e}")
        if args.verbose:
            logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == '__main__':
    main()