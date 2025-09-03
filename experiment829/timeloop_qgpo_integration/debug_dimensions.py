#!/usr/bin/env python3

import sys
sys.path.append('/root/GRL-tensortuing/experiment829/timeloop_qgpo_integration')

from data.dataset_processor import SoterDatasetProcessor
from easydict import EasyDict

# 使用minimal_example.py中的配置
config = EasyDict({
    'dataset': {
        'soter_path': '/root/Soter',
        'benchmarks_path': '/root/Soter/Benchmarks',
        'workload_name': 'deepbench_workload',
        'workload_types': ['deepbench_workload'],
        'dimension_order': ['N', 'C', 'H', 'W', 'K', 'R', 'S'],
        'train_ratio': 0.8,
        'batch_size': 16,
        'num_workers': 2,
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
        }
    },
    'project': {
        'output_dir': './experiments/minimal_timeloop_qgpo'
    }
})

print("Debug: Checking dimension configuration...")
print(f"Dimension order: {config.dataset.dimension_order}")
print(f"Number of dimensions in order: {len(config.dataset.dimension_order)}")

try:
    # 创建数据处理器
    processor = SoterDatasetProcessor(config)
    
    # 处理工作负载
    dimensions, configs, names = processor.process_workload('deepbench_workload')
    
    if dimensions:
        print(f"\nActual dimension shape: {dimensions[0].shape}")
        print(f"Number of dimensions: {len(dimensions[0])}")
        print(f"First sample dimensions: {dimensions[0]}")
        
        # 检查是否有额外的维度
        if len(dimensions[0]) != len(config.dataset.dimension_order):
            print(f"\nWARNING: Dimension mismatch!")
            print(f"Expected: {len(config.dataset.dimension_order)} dimensions")
            print(f"Actual: {len(dimensions[0])} dimensions")
    else:
        print("No dimensions found!")
        
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()