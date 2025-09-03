#!/usr/bin/env python3
"""Process Soter_v4 data according to the new logic.

This script processes all accelerator configurations and workloads from Soter_v4,
creating (accelerator, problem, workload) triplets and saving them to the dataset directory.
"""

import os
import yaml
import json
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any
import logging
from collections import defaultdict
import argparse

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SoterV4DataProcessor:
    """Process Soter_v4 data according to the new logic."""
    
    def __init__(self, soter_root: str, output_dir: str):
        self.soter_root = Path(soter_root)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 数据路径
        self.accelerators_path = self.soter_root / "SpatialAccelerators"
        self.workloads_path = self.soter_root / "TensorComputations"
        
        # 存储处理后的数据
        self.accelerator_configs = []
        self.workload_configs = []
        self.processed_samples = []
        
        logger.info(f"Soter root: {self.soter_root}")
        logger.info(f"Output directory: {self.output_dir}")
    
    def load_yaml_safe(self, file_path: Path) -> Dict:
        """安全加载YAML文件。"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.warning(f"Failed to load {file_path}: {e}")
            return {}
    
    def process_accelerators(self):
        """处理所有加速器配置。"""
        logger.info("Processing accelerator configurations...")
        
        for accel_dir in self.accelerators_path.iterdir():
            if not accel_dir.is_dir() or accel_dir.name.startswith('.'):
                continue
                
            accel_name = accel_dir.name
            in_config_dir = accel_dir / "in_config"
            
            if not in_config_dir.exists():
                logger.warning(f"No in_config directory found for {accel_name}")
                continue
            
            # 查找problem.yaml文件
            problem_file = in_config_dir / "problem.yaml"
            if not problem_file.exists():
                logger.warning(f"No problem.yaml found for {accel_name}")
                continue
            
            problem_config = self.load_yaml_safe(problem_file)
            if not problem_config:
                continue
            
            # 查找所有加速器配置文件（除了problem.yaml和mapspace相关文件）
            for config_file in in_config_dir.glob("*.yaml"):
                if config_file.name in ['problem.yaml', 'mapspace.yaml'] or 'mapspace' in config_file.name:
                    continue
                
                arch_config = self.load_yaml_safe(config_file)
                if not arch_config:
                    continue
                
                accelerator_data = {
                    'accelerator_name': accel_name,
                    'config_name': config_file.stem,
                    'config_file': str(config_file),
                    'problem_file': str(problem_file),
                    'architecture': arch_config,
                    'problem': problem_config
                }
                
                self.accelerator_configs.append(accelerator_data)
                logger.info(f"Loaded accelerator: {accel_name}/{config_file.stem}")
        
        logger.info(f"Total accelerator configurations: {len(self.accelerator_configs)}")
    
    def process_workloads(self):
        """处理所有workload配置。"""
        logger.info("Processing workload configurations...")
        
        for workload_dir in self.workloads_path.iterdir():
            if not workload_dir.is_dir() or workload_dir.name.startswith('.'):
                continue
            
            workload_type = workload_dir.name
            
            # 查找所有workload文件
            for workload_file in workload_dir.glob("*.yaml"):
                # 跳过非workload文件
                if workload_file.name in ['layers.yaml', 'unique_layers.yaml', 'graph.pkl']:
                    continue
                
                workload_config = self.load_yaml_safe(workload_file)
                if not workload_config or 'problem' not in workload_config:
                    continue
                
                workload_data = {
                    'workload_type': workload_type,
                    'workload_name': workload_file.stem,
                    'workload_file': str(workload_file),
                    'problem': workload_config['problem']
                }
                
                self.workload_configs.append(workload_data)
        
        logger.info(f"Total workload configurations: {len(self.workload_configs)}")
    
    def create_samples(self):
        """创建(加速器, workload)组合样本。"""
        logger.info("Creating accelerator-workload samples...")
        
        sample_id = 0
        for accel_config in self.accelerator_configs:
            for workload_config in self.workload_configs:
                sample = {
                    'sample_id': sample_id,
                    'accelerator': {
                        'name': accel_config['accelerator_name'],
                        'config_name': accel_config['config_name'],
                        'architecture': accel_config['architecture'],
                        'problem_template': accel_config['problem']
                    },
                    'workload': {
                        'type': workload_config['workload_type'],
                        'name': workload_config['workload_name'],
                        'problem': workload_config['problem']
                    },
                    'metadata': {
                        'accelerator_file': accel_config['config_file'],
                        'problem_file': accel_config['problem_file'],
                        'workload_file': workload_config['workload_file']
                    }
                }
                
                self.processed_samples.append(sample)
                sample_id += 1
        
        logger.info(f"Total samples created: {len(self.processed_samples)}")
    
    def extract_features(self, sample: Dict) -> Dict:
        """从样本中提取特征。"""
        # 提取加速器特征
        arch_features = self.extract_architecture_features(sample['accelerator']['architecture'])
        
        # 提取workload特征
        workload_features = self.extract_workload_features(sample['workload']['problem'])
        
        return {
            'architecture_features': arch_features,
            'workload_features': workload_features
        }
    
    def extract_architecture_features(self, arch_config: Dict) -> Dict:
        """提取架构特征。"""
        features = {
            'pe_count': 0,
            'memory_hierarchy': [],
            'bandwidth_info': {},
            'technology': 'unknown'
        }
        
        try:
            if 'architecture' in arch_config and 'subtree' in arch_config['architecture']:
                self._parse_architecture_recursive(arch_config['architecture']['subtree'], features)
        except Exception as e:
            logger.warning(f"Error extracting architecture features: {e}")
        
        return features
    
    def _parse_architecture_recursive(self, subtree: List, features: Dict):
        """递归解析架构层次结构。"""
        for node in subtree:
            if 'name' in node:
                # 检查PE数量
                if 'PE[' in node['name']:
                    # 解析PE范围，如PE[0..511]
                    if '..' in node['name']:
                        range_part = node['name'].split('[')[1].split(']')[0]
                        if '..' in range_part:
                            start, end = range_part.split('..')
                            features['pe_count'] = int(end) - int(start) + 1
                
                # 检查存储层次
                if 'local' in node:
                    for local_comp in node['local']:
                        if 'class' in local_comp:
                            mem_info = {
                                'name': local_comp.get('name', ''),
                                'class': local_comp['class'],
                                'attributes': local_comp.get('attributes', {})
                            }
                            features['memory_hierarchy'].append(mem_info)
                
                # 检查技术节点
                if 'attributes' in node and 'technology' in node['attributes']:
                    features['technology'] = node['attributes']['technology']
                
                # 递归处理子树
                if 'subtree' in node:
                    self._parse_architecture_recursive(node['subtree'], features)
    
    def extract_workload_features(self, problem: Dict) -> Dict:
        """提取workload特征。"""
        features = {
            'tensor_dims': {},
            'computation_type': 'unknown',
            'data_reuse': {}
        }
        
        try:
            # 提取张量维度
            for key, value in problem.items():
                if isinstance(value, (int, float)):
                    features['tensor_dims'][key] = value
            
            # 判断计算类型
            if 'shape' in problem:
                features['computation_type'] = problem['shape']
            
            # 计算数据重用度
            if 'C' in problem and 'K' in problem:
                features['data_reuse']['weight_reuse'] = problem.get('N', 1) * problem.get('P', 1) * problem.get('Q', 1)
                features['data_reuse']['input_reuse'] = problem.get('K', 1) * problem.get('R', 1) * problem.get('S', 1)
        
        except Exception as e:
            logger.warning(f"Error extracting workload features: {e}")
        
        return features
    
    def save_processed_data(self):
        """保存处理后的数据。"""
        logger.info("Saving processed data...")
        
        # 保存原始样本数据
        samples_file = self.output_dir / "soter_v4_samples.pkl"
        with open(samples_file, 'wb') as f:
            pickle.dump(self.processed_samples, f)
        logger.info(f"Saved {len(self.processed_samples)} samples to {samples_file}")
        
        # 保存特征数据
        features_data = []
        for sample in self.processed_samples:
            features = self.extract_features(sample)
            features_data.append({
                'sample_id': sample['sample_id'],
                'features': features,
                'metadata': sample['metadata']
            })
        
        features_file = self.output_dir / "soter_v4_features.pkl"
        with open(features_file, 'wb') as f:
            pickle.dump(features_data, f)
        logger.info(f"Saved features to {features_file}")
        
        # 保存统计信息
        stats = {
            'total_samples': len(self.processed_samples),
            'accelerator_configs': len(self.accelerator_configs),
            'workload_configs': len(self.workload_configs),
            'accelerator_types': list(set([acc['accelerator_name'] for acc in self.accelerator_configs])),
            'workload_types': list(set([wl['workload_type'] for wl in self.workload_configs]))
        }
        
        stats_file = self.output_dir / "dataset_stats.json"
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        logger.info(f"Saved statistics to {stats_file}")
        
        # 保存可读的样本摘要
        summary_file = self.output_dir / "samples_summary.txt"
        with open(summary_file, 'w') as f:
            f.write(f"Soter_v4 Dataset Summary\n")
            f.write(f"======================\n\n")
            f.write(f"Total samples: {stats['total_samples']}\n")
            f.write(f"Accelerator configurations: {stats['accelerator_configs']}\n")
            f.write(f"Workload configurations: {stats['workload_configs']}\n\n")
            
            f.write(f"Accelerator types: {', '.join(stats['accelerator_types'])}\n")
            f.write(f"Workload types: {', '.join(stats['workload_types'])}\n\n")
            
            f.write("Sample breakdown by accelerator:\n")
            accel_counts = defaultdict(int)
            for sample in self.processed_samples:
                accel_name = f"{sample['accelerator']['name']}/{sample['accelerator']['config_name']}"
                accel_counts[accel_name] += 1
            
            for accel, count in sorted(accel_counts.items()):
                f.write(f"  {accel}: {count} samples\n")
        
        logger.info(f"Saved summary to {summary_file}")
    
    def process_all(self):
        """处理所有数据。"""
        logger.info("Starting Soter_v4 data processing...")
        
        self.process_accelerators()
        self.process_workloads()
        self.create_samples()
        self.save_processed_data()
        
        logger.info("Data processing completed!")

def main():
    parser = argparse.ArgumentParser(description='Process Soter_v4 data')
    parser.add_argument('--soter_root', type=str, 
                       default='/root/Soter_v4/Soter_v4/Soter',
                       help='Path to Soter_v4 root directory')
    parser.add_argument('--output_dir', type=str,
                       default='/root/GRL-tensortuing/experiment829/dataset',
                       help='Output directory for processed data')
    
    args = parser.parse_args()
    
    processor = SoterV4DataProcessor(args.soter_root, args.output_dir)
    processor.process_all()

if __name__ == '__main__':
    main()