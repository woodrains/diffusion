"""SoterV4 Dataset Processor for Timeloop-QGPO Integration.

This module handles:
- Loading spatial accelerator configurations from Soter_v4
- Loading tensor computation workloads from Soter_v4
- Architecture feature extraction and normalization
- Workload feature extraction and normalization
- Sample construction for QGPO training
"""

import os
import yaml
import json
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from pathlib import Path
import hashlib
from collections import defaultdict

logger = logging.getLogger(__name__)

class SoterV4DatasetProcessor:
    """Processor for Soter_v4 spatial accelerators and tensor computations."""
    
    def __init__(self, config: Dict):
        self.config = config
        
        # 数据路径配置 - 更新为正确的Soter_v4路径
        soter_config = config['dataset']['soter_v4']
        self.soter_v4_path = Path(soter_config.get('soter_v4_path', '/root/Soter_v4/Soter_v4/Soter'))
        self.arch_path = self.soter_v4_path / 'SpatialAccelerators'
        self.workload_path = self.soter_v4_path / 'TensorComputations'
        
        # 验证路径存在
        if not self.soter_v4_path.exists():
            raise FileNotFoundError(f"Soter_v4 path not found: {self.soter_v4_path}")
        if not self.arch_path.exists():
            raise FileNotFoundError(f"SpatialAccelerators path not found: {self.arch_path}")
        if not self.workload_path.exists():
            raise FileNotFoundError(f"TensorComputations path not found: {self.workload_path}")
        
        # 预处理数据集路径
        self.preprocessed_dataset_path = Path(soter_config.get('preprocessed_dataset_path', 
                                                               '/root/GRL-tensortuing/experiment829/dataset'))
        
        # 特征维度配置
        self.arch_feature_dim = config['dataset'].get('arch_feature_dim', 32)
        self.workload_feature_dim = config['dataset'].get('workload_feature_dim', 16)
        
        # 归一化配置
        self.normalization_method = config['dataset']['normalization']['method']
        self.save_stats = config['dataset']['normalization']['save_stats']
        self.stats_file = config['dataset']['normalization']['stats_file']
        
        # 缓存配置
        self.use_cache = config['dataset'].get('use_cache', True)
        self.cache_dir = Path(config['dataset'].get('cache_dir', './cache/soter_v4'))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # 数据存储
        self.arch_configs = []
        self.workload_configs = []
        self.arch_features = []
        self.workload_features = []
        self.samples = []
        self.normalization_stats = {}
        
        logger.info(f"SoterV4DatasetProcessor initialized")
        logger.info(f"Soter_v4 base path: {self.soter_v4_path}")
        logger.info(f"Architecture path: {self.arch_path}")
        logger.info(f"Workload path: {self.workload_path}")
        logger.info(f"Preprocessed dataset path: {self.preprocessed_dataset_path}")
    
    def process_workload(self, workload_name: str, max_layers: Optional[int] = None):
        """处理workload数据，兼容旧接口"""
        logger.info(f"Processing workload: {workload_name}, max_layers: {max_layers}")
        
        # 加载预处理的数据
        try:
            train_samples, val_samples = self.load_preprocessed_data()
            
            # 提取层维度、配置和名称
            dimensions = []
            configs = []
            names = []
            
            # 从训练样本中提取信息
            for i, sample in enumerate(train_samples[:max_layers] if max_layers else train_samples):
                # 提取workload特征作为层维度
                workload_features = sample['workload_features']
                dimensions.append(workload_features)
                
                # 使用样本索引作为配置
                configs.append(sample)
                
                # 生成层名称
                names.append(f"layer_{i}")
            
            logger.info(f"Processed {len(dimensions)} layers")
            return dimensions, configs, names
            
        except Exception as e:
            logger.error(f"Failed to process workload: {e}")
            # 返回空数据作为fallback
            return [], [], []
    
    def parse_spatial_accelerator(self, arch_file: Path) -> Dict:
        """解析空间加速器配置文件。
        
        Args:
            arch_file: 架构配置文件路径
            
        Returns:
            架构配置字典
        """
        try:
            with open(arch_file, 'r') as f:
                if arch_file.suffix == '.yaml' or arch_file.suffix == '.yml':
                    arch_config = yaml.safe_load(f)
                elif arch_file.suffix == '.json':
                    arch_config = json.load(f)
                else:
                    logger.warning(f"Unsupported file format: {arch_file}")
                    return {}
            
            # 提取架构信息
            arch_dict = {
                'name': arch_file.stem,
                'file_path': str(arch_file),
                'raw_config': arch_config
            }
            
            # 查找对应的problem文件
            problem_file = None
            arch_dir = arch_file.parent
            
            # 在同一目录下查找problem.yaml
            potential_problem_files = [
                arch_dir / 'problem.yaml',
                arch_dir / 'problem.yml',
                arch_dir / 'Problem.yaml',
                arch_dir / 'Problem.yml'
            ]
            
            for pf in potential_problem_files:
                if pf.exists():
                    problem_file = pf
                    break
            
            # 如果找到problem文件，加载它
            if problem_file:
                try:
                    with open(problem_file, 'r') as f:
                        problem_config = yaml.safe_load(f)
                    arch_dict['problem_template'] = problem_config
                    arch_dict['problem_file'] = str(problem_file)
                    logger.debug(f"Loaded problem template from {problem_file}")
                except Exception as e:
                    logger.warning(f"Failed to load problem file {problem_file}: {e}")
                    arch_dict['problem_template'] = None
            else:
                logger.warning(f"No problem file found for architecture {arch_file}")
                arch_dict['problem_template'] = None
            
            # 解析架构层次结构
            if 'architecture' in arch_config:
                arch_dict.update(self._parse_architecture_hierarchy(arch_config['architecture']))
            
            return arch_dict
            
        except Exception as e:
            logger.error(f"Error parsing architecture file {arch_file}: {e}")
            return {}
    
    def _parse_architecture_hierarchy(self, arch_config: Dict) -> Dict:
        """解析架构层次结构。"""
        arch_info = {
            'pe_array_dims': [1, 1],  # [X, Y]
            'memory_hierarchy': [],
            'compute_units': 0,
            'total_sram_capacity': 0,
            'total_bandwidth': 0,
            'technology_node': '45nm'
        }
        
        def traverse_subtree(subtree, level=0):
            if isinstance(subtree, dict):
                # 处理单个组件
                if 'name' in subtree:
                    self._extract_component_info(subtree, arch_info, level)
                # 处理子树
                if 'subtree' in subtree:
                    if isinstance(subtree['subtree'], list):
                        for sub in subtree['subtree']:
                            traverse_subtree(sub, level + 1)
                    else:
                        traverse_subtree(subtree['subtree'], level + 1)
            elif isinstance(subtree, list):
                for sub in subtree:
                    traverse_subtree(sub, level)
        
        if 'subtree' in arch_config:
            traverse_subtree(arch_config['subtree'])
        
        return arch_info
    
    def _extract_component_info(self, component: Dict, arch_info: Dict, level: int):
        """提取组件信息。"""
        name = component.get('name', '')
        
        # 检测PE阵列
        if 'PE[' in name or 'pe[' in name.lower():
            # 提取PE数量
            import re
            match = re.search(r'\[(\d+)\.\.(\d+)\]', name)
            if match:
                start, end = int(match.group(1)), int(match.group(2))
                pe_count = end - start + 1
                arch_info['compute_units'] = pe_count
                # 估算PE阵列维度
                import math
                sqrt_pe = int(math.sqrt(pe_count))
                arch_info['pe_array_dims'] = [sqrt_pe, pe_count // sqrt_pe]
        
        # 处理本地组件
        if 'local' in component:
            for local_comp in component['local']:
                self._extract_memory_info(local_comp, arch_info, level)
    
    def _extract_memory_info(self, memory_comp: Dict, arch_info: Dict, level: int):
        """提取存储器信息。"""
        if 'class' in memory_comp:
            mem_class = memory_comp['class'].lower()
            attributes = memory_comp.get('attributes', {})
            
            mem_info = {
                'name': memory_comp.get('name', ''),
                'class': mem_class,
                'level': level,
                'capacity': 0,
                'bandwidth': 0,
                'word_bits': attributes.get('word-bits', 16)
            }
            
            # 计算容量
            if 'depth' in attributes and 'width' in attributes:
                depth = attributes['depth']
                width = attributes['width']
                word_bits = attributes.get('word-bits', 16)
                mem_info['capacity'] = depth * width * word_bits // 8  # bytes
            
            # 计算带宽
            if 'read_bandwidth' in attributes:
                mem_info['bandwidth'] = attributes['read_bandwidth']
            elif 'bandwidth' in attributes:
                mem_info['bandwidth'] = attributes['bandwidth']
            
            arch_info['memory_hierarchy'].append(mem_info)
            
            # 累计SRAM容量
            if mem_class in ['sram', 'regfile']:
                arch_info['total_sram_capacity'] += mem_info['capacity']
            
            # 累计带宽
            arch_info['total_bandwidth'] += mem_info['bandwidth']
    
    def parse_tensor_computation(self, workload_file: Path) -> Dict:
        """解析张量计算workload配置文件。
        
        Args:
            workload_file: workload配置文件路径
            
        Returns:
            workload配置字典
        """
        try:
            with open(workload_file, 'r') as f:
                if workload_file.suffix == '.yaml' or workload_file.suffix == '.yml':
                    workload_config = yaml.safe_load(f)
                elif workload_file.suffix == '.json':
                    workload_config = json.load(f)
                else:
                    logger.warning(f"Unsupported file format: {workload_file}")
                    return {}
            
            # 提取workload信息
            workload_dict = {
                'name': workload_file.stem,
                'file_path': str(workload_file),
                'raw_config': workload_config
            }
            
            # 解析problem配置
            if 'problem' in workload_config:
                workload_dict.update(self._parse_problem_config(workload_config['problem']))
            else:
                workload_dict.update(self._parse_problem_config(workload_config))
            
            return workload_dict
            
        except Exception as e:
            logger.error(f"Error parsing workload file {workload_file}: {e}")
            return {}
    
    def _parse_problem_config(self, problem_config: Dict) -> Dict:
        """解析problem配置。"""
        # 标准维度映射
        dimension_mapping = {
            'N': 'batch_size',
            'C': 'input_channels', 
            'H': 'input_height',
            'W': 'input_width',
            'K': 'output_channels',
            'P': 'output_height', 
            'Q': 'output_width',
            'R': 'filter_height',
            'S': 'filter_width',
            'Hstride': 'stride_h',
            'Wstride': 'stride_w',
            'Hdilation': 'dilation_h',
            'Wdilation': 'dilation_w'
        }
        
        workload_info = {
            'operation_type': problem_config.get('shape', 'cnn-layer'),
            'dimensions': {},
            'compute_intensity': 0,
            'memory_footprint': 0
        }
        
        # 提取维度信息
        for key, value in problem_config.items():
            if key in dimension_mapping:
                workload_info['dimensions'][dimension_mapping[key]] = value
            else:
                workload_info['dimensions'][key] = value
        
        # 计算计算强度和内存占用
        dims = workload_info['dimensions']
        
        # 尝试从不同的维度名称中提取值
        n = dims.get('batch_size', dims.get('N', 1))
        k = dims.get('output_channels', dims.get('K', 1))
        p = dims.get('output_height', dims.get('P', 1))
        q = dims.get('output_width', dims.get('Q', 1))
        c = dims.get('input_channels', dims.get('C', 1))
        r = dims.get('filter_height', dims.get('R', 1))
        s = dims.get('filter_width', dims.get('S', 1))
        h = dims.get('input_height', dims.get('H', p))
        w = dims.get('input_width', dims.get('W', q))
        
        # 确保所有值都是数字
        try:
            n, k, p, q, c, r, s, h, w = map(int, [n, k, p, q, c, r, s, h, w])
            
            # 估算计算量 (MACs)
            workload_info['compute_intensity'] = n * k * p * q * c * r * s
            
            # 估算内存占用 (elements)
            input_size = n * c * h * w
            weight_size = k * c * r * s
            output_size = n * k * p * q
            workload_info['memory_footprint'] = input_size + weight_size + output_size
        except (ValueError, TypeError) as e:
            logger.warning(f"Error calculating workload metrics: {e}")
            workload_info['compute_intensity'] = 1
            workload_info['memory_footprint'] = 1
        
        return workload_info
    
    def extract_arch_features(self, arch_dict: Dict) -> np.ndarray:
        """提取架构特征向量。
        
        Args:
            arch_dict: 架构配置字典
            
        Returns:
            架构特征向量
        """
        features = []
        
        # PE阵列特征
        pe_dims = arch_dict.get('pe_array_dims', [1, 1])
        features.extend(pe_dims)
        features.append(arch_dict.get('compute_units', 1))
        
        # 存储层次特征
        features.append(arch_dict.get('total_sram_capacity', 0))
        features.append(arch_dict.get('total_bandwidth', 0))
        features.append(len(arch_dict.get('memory_hierarchy', [])))
        
        # 存储器层次详细特征
        memory_hierarchy = arch_dict.get('memory_hierarchy', [])
        
        # 按层级统计
        level_capacities = [0] * 4  # 最多4层
        level_bandwidths = [0] * 4
        
        for mem in memory_hierarchy:
            level = min(mem.get('level', 0), 3)
            level_capacities[level] += mem.get('capacity', 0)
            level_bandwidths[level] += mem.get('bandwidth', 0)
        
        features.extend(level_capacities)
        features.extend(level_bandwidths)
        
        # 填充到固定长度
        while len(features) < self.arch_feature_dim:
            features.append(0.0)
        
        # 截断到固定长度
        features = features[:self.arch_feature_dim]
        
        return np.array(features, dtype=np.float32)
    
    def extract_workload_features(self, workload_dict: Dict) -> np.ndarray:
        """提取workload特征向量。
        
        Args:
            workload_dict: workload配置字典
            
        Returns:
            workload特征向量
        """
        features = []
        
        # 操作类型编码 (one-hot)
        op_type = workload_dict.get('operation_type', 'cnn-layer')
        op_types = ['cnn-layer', 'gemm', 'conv', 'depthwise']
        op_encoding = [1.0 if op_type == ot else 0.0 for ot in op_types]
        features.extend(op_encoding)
        
        # 维度特征
        dims = workload_dict.get('dimensions', {})
        dimension_keys = ['batch_size', 'input_channels', 'input_height', 'input_width',
                         'output_channels', 'output_height', 'output_width', 
                         'filter_height', 'filter_width']
        
        for key in dimension_keys:
            features.append(float(dims.get(key, 1)))
        
        # 计算特征
        features.append(float(workload_dict.get('compute_intensity', 0)))
        features.append(float(workload_dict.get('memory_footprint', 0)))
        
        # 填充到固定长度
        while len(features) < self.workload_feature_dim:
            features.append(0.0)
        
        # 截断到固定长度
        features = features[:self.workload_feature_dim]
        
        return np.array(features, dtype=np.float32)
    
    def load_all_data(self) -> Tuple[List[Dict], List[Dict]]:
        """加载所有架构和workload数据。
        
        Returns:
            (架构配置列表, workload配置列表)
        """
        # 检查缓存
        cache_file = self.cache_dir / 'soter_v4_data.pkl'
        if self.use_cache and cache_file.exists():
            logger.info(f"Loading cached data from {cache_file}")
            try:
                with open(cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                    return cached_data['arch_configs'], cached_data['workload_configs']
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}")
        
        # 加载架构配置
        logger.info("Loading spatial accelerator configurations...")
        arch_configs = []
        for arch_dir in self.arch_path.iterdir():
            if arch_dir.is_dir():
                logger.info(f"Processing architecture directory: {arch_dir.name}")
                # 直接在架构目录下查找配置文件
                config_files = []
                
                # 查找YAML配置文件
                for pattern in ['*.yaml', '*.yml']:
                    config_files.extend(list(arch_dir.glob(pattern)))
                
                # 如果没有找到配置文件，检查子目录
                if not config_files:
                    for subdir in arch_dir.iterdir():
                        if subdir.is_dir():
                            for pattern in ['*.yaml', '*.yml']:
                                config_files.extend(list(subdir.glob(pattern)))
                
                # 过滤掉明显的输出文件和临时文件
                valid_config_files = []
                for config_file in config_files:
                    if (not config_file.name.startswith('_') and 
                        not config_file.name.startswith('output') and
                        not config_file.name.startswith('result') and
                        config_file.name not in ['layers.yaml', 'unique_layers.yaml']):
                        valid_config_files.append(config_file)
                
                logger.info(f"Found {len(valid_config_files)} valid config files in {arch_dir.name}")
                
                # 解析配置文件
                for config_file in valid_config_files:
                    arch_dict = self.parse_spatial_accelerator(config_file)
                    if arch_dict:
                        arch_dict['arch_type'] = arch_dir.name
                        arch_configs.append(arch_dict)
                        logger.debug(f"Loaded architecture config: {config_file.name}")
        
        logger.info(f"Loaded {len(arch_configs)} architecture configurations")
        
        # 加载workload配置
        logger.info("Loading tensor computation workloads...")
        workload_configs = []
        for workload_dir in self.workload_path.iterdir():
            if workload_dir.is_dir():
                logger.info(f"Processing workload directory: {workload_dir.name}")
                # 查找workload文件，排除以_开头的输出文件和特殊文件
                workload_files = list(workload_dir.glob('*.yaml')) + list(workload_dir.glob('*.yml'))
                
                # 如果没有找到配置文件，检查子目录
                if not workload_files:
                    for subdir in workload_dir.iterdir():
                        if subdir.is_dir():
                            workload_files.extend(list(subdir.glob('*.yaml')))
                            workload_files.extend(list(subdir.glob('*.yml')))
                
                valid_workload_files = []
                for workload_file in workload_files:
                    # 现在我们要包含_outputs_*.yaml文件，因为这些是实际的workload文件
                    if (workload_file.name.startswith('_outputs_') and workload_file.name.endswith('.yaml')) or (
                        not workload_file.name.startswith('_') and 
                        not workload_file.name.startswith('output') and
                        not workload_file.name.startswith('result') and
                        workload_file.name not in ['layers.yaml', 'unique_layers.yaml', 'graph.pkl']):
                        valid_workload_files.append(workload_file)
                
                logger.info(f"Found {len(valid_workload_files)} valid workload files in {workload_dir.name}")
                
                # 限制每个workload目录的文件数量以避免过多数据
                if len(valid_workload_files) > 20:
                    valid_workload_files = valid_workload_files[:20]
                    logger.info(f"Limited workload files to {len(valid_workload_files)} for {workload_dir.name}")
                
                for workload_file in valid_workload_files:
                     workload_dict = self.parse_tensor_computation(workload_file)
                     if workload_dict:
                         workload_dict['workload_type'] = workload_dir.name
                         workload_configs.append(workload_dict)
                         logger.debug(f"Loaded workload config: {workload_file.name}")
        
        logger.info(f"Loaded {len(workload_configs)} workload configurations")
        
        # 限制数据量以避免内存问题
        if len(arch_configs) > 50:
            arch_configs = arch_configs[:50]
            logger.info(f"Limited architecture configurations to {len(arch_configs)}")
        
        if len(workload_configs) > 200:
            workload_configs = workload_configs[:200]
            logger.info(f"Limited workload configurations to {len(workload_configs)}")
        
        # 保存缓存
        if self.use_cache:
            try:
                with open(cache_file, 'wb') as f:
                    pickle.dump({
                        'arch_configs': arch_configs,
                        'workload_configs': workload_configs
                    }, f)
                logger.info(f"Cached data saved to {cache_file}")
            except Exception as e:
                logger.warning(f"Failed to save cache: {e}")
        
        return arch_configs, workload_configs
    
    def create_samples(self, arch_configs: List[Dict], workload_configs: List[Dict], 
                      train_ratio: float = 0.8) -> Tuple[List[Dict], List[Dict]]:
        """创建训练和验证样本。
        
        Args:
            arch_configs: 架构配置列表
            workload_configs: workload配置列表
            train_ratio: 训练集比例
            
        Returns:
            (训练样本列表, 验证样本列表)
        """
        samples = []
        
        # 创建所有可能的(arch, workload)组合
        for arch_config in arch_configs:
            for workload_config in workload_configs:
                sample = {
                    'arch': arch_config,
                    'workload': workload_config,
                    'arch_features': self.extract_arch_features(arch_config),
                    'workload_features': self.extract_workload_features(workload_config)
                }
                samples.append(sample)
        
        logger.info(f"Created {len(samples)} samples")
        
        # 按workload划分训练/验证集
        workload_names = list(set([s['workload']['workload_type'] for s in samples]))
        np.random.seed(42)  # 设置随机种子确保可重复性
        np.random.shuffle(workload_names)
        
        train_workloads = set(workload_names[:int(len(workload_names) * train_ratio)])
        
        train_samples = [s for s in samples if s['workload']['workload_type'] in train_workloads]
        val_samples = [s for s in samples if s['workload']['workload_type'] not in train_workloads]
        
        logger.info(f"Train samples: {len(train_samples)}, Val samples: {len(val_samples)}")
        
        return train_samples, val_samples
    
    def load_preprocessed_data(self) -> Tuple[List[Dict], List[Dict]]:
        """加载预处理的数据集。
        
        Returns:
            (训练样本列表, 验证样本列表)
        """
        samples_file = self.preprocessed_dataset_path / "soter_v4_samples.pkl"
        
        if not samples_file.exists():
            logger.error(f"Preprocessed dataset not found at {samples_file}")
            logger.info("Please run process_soter_v4_data.py first to generate the dataset")
            raise FileNotFoundError(f"Preprocessed dataset not found: {samples_file}")
        
        logger.info(f"Loading preprocessed data from {samples_file}")
        
        try:
            with open(samples_file, 'rb') as f:
                preprocessed_samples = pickle.load(f)
            
            logger.info(f"Loaded {len(preprocessed_samples)} preprocessed samples")
            
            # 转换为训练格式
            converted_samples = []
            for sample in preprocessed_samples:
                converted_sample = {
                    'arch': {
                        'name': sample['accelerator']['name'],
                        'config_name': sample['accelerator']['config_name'],
                        'raw_config': sample['accelerator']['architecture'],
                        'problem_template': sample['accelerator']['problem_template']
                    },
                    'workload': {
                        'workload_type': sample['workload']['type'],
                        'workload_name': sample['workload']['name'],
                        'problem': sample['workload']['problem']
                    },
                    'metadata': sample['metadata']
                }
                
                # 提取特征
                converted_sample['arch_features'] = self.extract_arch_features(converted_sample['arch'])
                converted_sample['workload_features'] = self.extract_workload_features(converted_sample['workload'])
                
                converted_samples.append(converted_sample)
            
            # 按workload类型划分训练/验证集
            workload_types = list(set([s['workload']['workload_type'] for s in converted_samples]))
            np.random.seed(42)  # 设置随机种子确保可重复性
            np.random.shuffle(workload_types)
            
            train_ratio = 0.8
            train_workload_types = set(workload_types[:int(len(workload_types) * train_ratio)])
            
            train_samples = [s for s in converted_samples if s['workload']['workload_type'] in train_workload_types]
            val_samples = [s for s in converted_samples if s['workload']['workload_type'] not in train_workload_types]
            
            logger.info(f"Train samples: {len(train_samples)}, Val samples: {len(val_samples)}")
            logger.info(f"Train workload types: {sorted(train_workload_types)}")
            logger.info(f"Val workload types: {sorted(set(workload_types) - train_workload_types)}")
            
            return train_samples, val_samples
            
        except Exception as e:
            logger.error(f"Error loading preprocessed data: {e}")
            raise
    
    def compute_normalization_stats(self, samples: List[Dict]):
        """计算归一化统计信息。
        
        Args:
            samples: 样本列表
        """
        if not samples:
            return
        
        # 收集所有特征
        arch_features = np.stack([s['arch_features'] for s in samples])
        workload_features = np.stack([s['workload_features'] for s in samples])
        
        # 计算统计信息
        if self.normalization_method == "log_standard":
            # 对数变换后标准化
            log_arch = np.log10(np.maximum(arch_features, 1e-8))
            log_workload = np.log10(np.maximum(workload_features, 1e-8))
            
            self.normalization_stats = {
                'arch_mean': np.mean(log_arch, axis=0),
                'arch_std': np.std(log_arch, axis=0) + 1e-8,
                'workload_mean': np.mean(log_workload, axis=0),
                'workload_std': np.std(log_workload, axis=0) + 1e-8
            }
        elif self.normalization_method == "minmax":
            self.normalization_stats = {
                'arch_min': np.min(arch_features, axis=0),
                'arch_max': np.max(arch_features, axis=0),
                'workload_min': np.min(workload_features, axis=0),
                'workload_max': np.max(workload_features, axis=0)
            }
        elif self.normalization_method == "standard":
            self.normalization_stats = {
                'arch_mean': np.mean(arch_features, axis=0),
                'arch_std': np.std(arch_features, axis=0) + 1e-8,
                'workload_mean': np.mean(workload_features, axis=0),
                'workload_std': np.std(workload_features, axis=0) + 1e-8
            }
        
        # 保存统计信息
        if self.save_stats:
            stats_path = Path(self.stats_file)
            stats_path.parent.mkdir(parents=True, exist_ok=True)
            with open(stats_path, 'wb') as f:
                pickle.dump(self.normalization_stats, f)
            logger.info(f"Normalization stats saved to {stats_path}")
    
    def normalize_features(self, arch_features: np.ndarray, workload_features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """归一化特征。
        
        Args:
            arch_features: 架构特征
            workload_features: workload特征
            
        Returns:
            (归一化后的架构特征, 归一化后的workload特征)
        """
        if not self.normalization_stats:
            return arch_features, workload_features
        
        if self.normalization_method == "log_standard":
            log_arch = np.log10(np.maximum(arch_features, 1e-8))
            log_workload = np.log10(np.maximum(workload_features, 1e-8))
            
            norm_arch = (log_arch - self.normalization_stats['arch_mean']) / self.normalization_stats['arch_std']
            norm_workload = (log_workload - self.normalization_stats['workload_mean']) / self.normalization_stats['workload_std']
        elif self.normalization_method == "minmax":
            arch_range = self.normalization_stats['arch_max'] - self.normalization_stats['arch_min']
            workload_range = self.normalization_stats['workload_max'] - self.normalization_stats['workload_min']
            
            norm_arch = (arch_features - self.normalization_stats['arch_min']) / (arch_range + 1e-8)
            norm_workload = (workload_features - self.normalization_stats['workload_min']) / (workload_range + 1e-8)
        elif self.normalization_method == "standard":
            norm_arch = (arch_features - self.normalization_stats['arch_mean']) / self.normalization_stats['arch_std']
            norm_workload = (workload_features - self.normalization_stats['workload_mean']) / self.normalization_stats['workload_std']
        else:
            norm_arch = arch_features
            norm_workload = workload_features
        
        return norm_arch.astype(np.float32), norm_workload.astype(np.float32)


class TimeloopQGPODatasetV4(Dataset):
    """PyTorch Dataset for Timeloop-QGPO training with SoterV4 data."""
    
    def __init__(self, samples: List[Dict], processor: SoterV4DatasetProcessor):
        self.samples = samples
        self.processor = processor
        
        # 预处理所有样本的特征
        self._preprocess_features()
    
    def _preprocess_features(self):
        """预处理所有样本的特征。"""
        for sample in self.samples:
            arch_features = sample['arch_features']
            workload_features = sample['workload_features']
            
            # 归一化
            norm_arch, norm_workload = self.processor.normalize_features(arch_features, workload_features)
            
            # 拼接状态向量
            state = np.concatenate([norm_arch, norm_workload])
            sample['state'] = state
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        return {
            'state': torch.from_numpy(sample['state']).float(),
            'dimensions': torch.from_numpy(sample['state']).float(),  # 兼容原始格式
            'config': {
                'architecture': sample['arch'],
                'workload': sample['workload']
            },
            'name': f"sample_{idx}"
        }


def create_soter_v4_dataloader(config: Dict, split: str = 'train') -> DataLoader:
    """创建SoterV4数据加载器。
    
    Args:
        config: 配置字典
        split: 数据集划分 ('train' 或 'val')
        
    Returns:
        DataLoader实例
    """
    processor = SoterV4DatasetProcessor(config)
    
    # 加载预处理的数据
    try:
        train_samples, val_samples = processor.load_preprocessed_data()
        logger.info("Successfully loaded preprocessed data")
    except FileNotFoundError:
        logger.warning("Preprocessed data not found, falling back to processing raw data")
        # 回退到原始数据处理
        arch_configs, workload_configs = processor.load_all_data()
        train_samples, val_samples = processor.create_samples(arch_configs, workload_configs, train_ratio=0.8)
    
    # 计算归一化统计信息（仅在训练集上）
    processor.compute_normalization_stats(train_samples)
    
    # 选择数据集
    samples = train_samples if split == 'train' else val_samples
    
    # 创建数据集
    dataset = TimeloopQGPODatasetV4(samples, processor)
    
    # 创建数据加载器
    # 尝试从不同的配置路径获取batch_size和num_workers
    batch_size = 32  # 默认值
    num_workers = 4  # 默认值
    
    if 'dataset' in config and 'soter_v4' in config['dataset'] and 'dataloader' in config['dataset']['soter_v4']:
        batch_size = config['dataset']['soter_v4']['dataloader']['batch_size']
        num_workers = config['dataset']['soter_v4']['dataloader'].get('num_workers', 4)
    elif 'training' in config:
        if 'batch_size' in config['training']:
            batch_size = config['training']['batch_size']
        if 'num_workers' in config['training']:
            num_workers = config['training']['num_workers']
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader, processor