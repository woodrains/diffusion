#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试 Timeloop-v2.0 集成

这个脚本测试 Timeloop-v2.0 是否能够正确运行并与 QGPO 集成。
"""

import os
import sys
import subprocess
import logging
from pathlib import Path

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_timeloop_v2_executable():
    """测试 Timeloop-v2.0 可执行文件是否正常工作"""
    logger.info("Testing Timeloop-v2.0 executable...")
    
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

def test_timeloop_integration():
    """测试 Timeloop 与 QGPO 的集成"""
    logger.info("Testing Timeloop-QGPO integration...")
    
    try:
        # 添加项目路径
        project_root = Path('/root/GRL-tensortuing/experiment829')
        sys.path.append(str(project_root))
        
        # 导入集成模块
        from timeloop_qgpo_integration.reward import TimeloopRewardCalculator
        
        # 创建测试配置
        config = {
            'timeloop': {
                'timeloop_base_path': '/root/Soter_v4/Soter_v4/timeloop-v2.0',
                'bin_dir': '/root/Soter_v4/Soter_v4/timeloop-v2.0/bin',
                'lib_dir': '/root/Soter_v4/Soter_v4/timeloop-v2.0/lib',
                'accelerators_path': '/root/Soter/SpatialAccelerators',
                'accelerator_type': 'Simba',
                'primary_objective': 'cycles',
                'parallel_workers': 1,
                'timeout_seconds': 30.0,
                'temp_dir': './temp/timeloop_test'
            },
            'reward': {
                'weights': {
                    'performance': 0.7,
                    'validity': 0.2,
                    'diversity': 0.1
                },
                'penalties': {
                    'invalid_mapping': -10.0,
                    'timeout': -5.0,
                    'overflow': -5.0
                },
                'diversity': {
                    'window_size': 100
                }
            },
            'environment': {
                'action_space': {
                    'num_buffer_levels': 3,
                    'steps_per_level': 4,
                    'num_primes': 8,
                    'action_dim_per_step': 17
                },
                'constraints': {
                    'max_tile_size': 1024,
                    'max_spatial_tile': 64
                }
            }
        }
        
        # 创建奖励计算器
        reward_calculator = TimeloopRewardCalculator(config)
        
        logger.info("✅ TimeloopRewardCalculator created successfully")
        logger.info(f"Architecture file: {reward_calculator.arch_file_path}")
        logger.info(f"Timeloop base path: {reward_calculator.timeloop_base_path}")
        logger.info(f"Timeloop bin dir: {reward_calculator.timeloop_bin_dir}")
        logger.info(f"Timeloop lib dir: {reward_calculator.timeloop_lib_dir}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Timeloop-QGPO integration test failed: {e}")
        import traceback
        logger.error(f"Full traceback: {traceback.format_exc()}")
        return False

def main():
    """主测试函数"""
    logger.info("Starting Timeloop-v2.0 integration tests...")
    
    # 测试 1: Timeloop-v2.0 可执行文件
    test1_passed = test_timeloop_v2_executable()
    
    # 测试 2: Timeloop-QGPO 集成
    test2_passed = test_timeloop_integration()
    
    # 总结结果
    logger.info("\n" + "="*50)
    logger.info("TEST RESULTS SUMMARY:")
    logger.info(f"1. Timeloop-v2.0 executable: {'✅ PASSED' if test1_passed else '❌ FAILED'}")
    logger.info(f"2. Timeloop-QGPO integration: {'✅ PASSED' if test2_passed else '❌ FAILED'}")
    
    if test1_passed and test2_passed:
        logger.info("\n🎉 All tests passed! Timeloop-v2.0 integration is working correctly.")
        return True
    else:
        logger.info("\n⚠️  Some tests failed. Please check the logs above for details.")
        return False

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)