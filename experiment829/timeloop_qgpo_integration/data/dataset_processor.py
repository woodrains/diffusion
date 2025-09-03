"""Dataset processor for Soter benchmarks integration with QGPO.

This module handles:
- Loading layer configurations from Soter Benchmarks
- Dimension alignment with Timeloop requirements
- Data normalization and preprocessing
- PyTorch dataset wrapper for training
"""

import os
import yaml
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional, Union
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class SoterDatasetProcessor:
    """Processor for Soter benchmark datasets."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.soter_path = config['dataset']['soter_path']
        self.benchmarks_path = config['dataset']['benchmarks_path']
        self.dimension_order = config['dataset']['dimension_order']
        
        # Normalization settings
        self.normalization_method = config['dataset']['normalization']['method']
        self.save_stats = config['dataset']['normalization']['save_stats']
        self.stats_file = config['dataset']['normalization']['stats_file']
        
        # Data storage
        self.layer_configs = []
        self.layer_dimensions = []
        self.layer_names = []
        self.normalization_stats = {}
        
    def load_workload(self, workload_name: str) -> List[Dict]:
        """Load layer configurations from a specific workload.
        
        Args:
            workload_name: Name of the workload (e.g., 'deepbench_workload')
            
        Returns:
            List of layer configuration dictionaries
        """
        workload_path = Path(self.benchmarks_path) / workload_name
        
        if not workload_path.exists():
            raise FileNotFoundError(f"Workload path not found: {workload_path}")
            
        # Try to load from layers.yaml first
        layers_file = workload_path / "layers.yaml"
        layer_configs = []
        
        if layers_file.exists():
            logger.info(f"Loading layers from {layers_file}")
            with open(layers_file, 'r') as f:
                layer_names = yaml.safe_load(f)
                
            # Load individual layer files
            for layer_name in layer_names:
                layer_file = workload_path / f"{layer_name}.yaml"
                if layer_file.exists():
                    with open(layer_file, 'r') as f:
                        layer_config = yaml.safe_load(f)
                        layer_config['name'] = layer_name
                        layer_configs.append(layer_config)
                else:
                    logger.warning(f"Layer file not found: {layer_file}")
        else:
            # Scan directory for .yaml files
            logger.info(f"Scanning directory {workload_path} for layer files")
            for yaml_file in workload_path.glob("*.yaml"):
                if yaml_file.name != "layers.yaml":
                    with open(yaml_file, 'r') as f:
                        layer_config = yaml.safe_load(f)
                        layer_config['name'] = yaml_file.stem
                        layer_configs.append(layer_config)
                        
        logger.info(f"Loaded {len(layer_configs)} layers from {workload_name}")
        return layer_configs
    
    def extract_dimensions(self, layer_config: Dict) -> np.ndarray:
        """Extract and align layer dimensions according to Timeloop requirements.
        
        Args:
            layer_config: Layer configuration dictionary
            
        Returns:
            Numpy array of dimension values in the specified order
        """
        # Extract problem configuration if it exists
        if 'problem' in layer_config:
            problem_config = layer_config['problem']
        else:
            problem_config = layer_config
        
        # Default values for missing dimensions
        default_values = {
            'C': 1, 'K': 1, 'N': 1, 'H': 1, 'W': 1, 'P': 1, 'Q': 1, 'R': 1, 'S': 1,
            'Hdilation': 1, 'Hstride': 1, 'Wdilation': 1, 'Wstride': 1
        }
        
        # Map P/Q to H/W if H/W are not present
        if 'H' not in problem_config and 'P' in problem_config:
            problem_config['H'] = problem_config['P']
        if 'W' not in problem_config and 'Q' in problem_config:
            problem_config['W'] = problem_config['Q']
        
        dimensions = []
        for dim_name in self.dimension_order:
            if dim_name in problem_config:
                dimensions.append(float(problem_config[dim_name]))
            else:
                dimensions.append(float(default_values[dim_name]))
                logger.debug(f"Using default value {default_values[dim_name]} for {dim_name}")
                
        return np.array(dimensions, dtype=np.float32)
    
    def normalize_dimensions(self, dimensions: np.ndarray) -> np.ndarray:
        """Normalize dimension values.
        
        Args:
            dimensions: Raw dimension values
            
        Returns:
            Normalized dimension values
        """
        if self.normalization_method == "log_standard":
            # Apply log transform then standardize
            log_dims = np.log10(np.maximum(dimensions, 1e-8))  # Avoid log(0)
            if 'mean' in self.normalization_stats:
                normalized = (log_dims - self.normalization_stats['mean']) / self.normalization_stats['std']
            else:
                normalized = log_dims
        elif self.normalization_method == "minmax":
            if 'min' in self.normalization_stats:
                normalized = (dimensions - self.normalization_stats['min']) / (self.normalization_stats['max'] - self.normalization_stats['min'])
            else:
                normalized = dimensions
        elif self.normalization_method == "standard":
            if 'mean' in self.normalization_stats:
                normalized = (dimensions - self.normalization_stats['mean']) / self.normalization_stats['std']
            else:
                normalized = dimensions
        else:
            normalized = dimensions
            
        return normalized.astype(np.float32)
    
    def denormalize_dimensions(self, normalized_dims: np.ndarray) -> np.ndarray:
        """Reverse normalization to get original dimension values.
        
        Args:
            normalized_dims: Normalized dimension values
            
        Returns:
            Original dimension values
        """
        if self.normalization_method == "log_standard":
            if 'mean' in self.normalization_stats:
                log_dims = normalized_dims * self.normalization_stats['std'] + self.normalization_stats['mean']
                original = np.power(10, log_dims)
            else:
                original = np.power(10, normalized_dims)
        elif self.normalization_method == "minmax":
            if 'min' in self.normalization_stats:
                original = normalized_dims * (self.normalization_stats['max'] - self.normalization_stats['min']) + self.normalization_stats['min']
            else:
                original = normalized_dims
        elif self.normalization_method == "standard":
            if 'mean' in self.normalization_stats:
                original = normalized_dims * self.normalization_stats['std'] + self.normalization_stats['mean']
            else:
                original = normalized_dims
        else:
            original = normalized_dims
            
        return original.astype(np.float32)
    
    def compute_normalization_stats(self, all_dimensions: List[np.ndarray]):
        """Compute normalization statistics from all dimension data.
        
        Args:
            all_dimensions: List of dimension arrays
        """
        if not all_dimensions:
            return
            
        stacked_dims = np.stack(all_dimensions, axis=0)
        
        if self.normalization_method == "log_standard":
            log_dims = np.log10(np.maximum(stacked_dims, 1e-8))
            self.normalization_stats = {
                'mean': np.mean(log_dims, axis=0),
                'std': np.std(log_dims, axis=0) + 1e-8  # Avoid division by zero
            }
        elif self.normalization_method == "minmax":
            self.normalization_stats = {
                'min': np.min(stacked_dims, axis=0),
                'max': np.max(stacked_dims, axis=0)
            }
        elif self.normalization_method == "standard":
            self.normalization_stats = {
                'mean': np.mean(stacked_dims, axis=0),
                'std': np.std(stacked_dims, axis=0) + 1e-8
            }
            
        logger.info(f"Computed normalization stats using {self.normalization_method} method")
    
    def process_workload(self, workload_name: str, max_layers: Optional[int] = None) -> Tuple[List[np.ndarray], List[Dict], List[str]]:
        """Process a complete workload.
        
        Args:
            workload_name: Name of the workload to process
            max_layers: Maximum number of layers to process (for efficiency)
            
        Returns:
            Tuple of (dimension_arrays, layer_configs, layer_names)
        """
        # Load layer configurations
        layer_configs = self.load_workload(workload_name)
        
        # Limit number of layers if specified
        if max_layers and len(layer_configs) > max_layers:
            layer_configs = layer_configs[:max_layers]
            logger.info(f"Limited to {max_layers} layers for efficiency")
        
        # Extract dimensions
        all_dimensions = []
        processed_configs = []
        processed_names = []
        
        for config in layer_configs:
            try:
                dimensions = self.extract_dimensions(config)
                all_dimensions.append(dimensions)
                processed_configs.append(config)
                processed_names.append(config.get('name', 'unknown'))
            except Exception as e:
                logger.warning(f"Failed to process layer {config.get('name', 'unknown')}: {e}")
                continue
        
        # Compute normalization statistics
        self.compute_normalization_stats(all_dimensions)
        
        # Normalize dimensions
        normalized_dimensions = [self.normalize_dimensions(dims) for dims in all_dimensions]
        
        # Save normalization stats if requested
        if self.save_stats and self.normalization_stats:
            # Get output directory from config, with fallback
            if 'project' in self.config and 'output_dir' in self.config['project']:
                output_dir = self.config['project']['output_dir']
            else:
                output_dir = './experiments/default'
            
            stats_path = Path(output_dir) / self.stats_file
            stats_path.parent.mkdir(parents=True, exist_ok=True)
            with open(stats_path, 'wb') as f:
                pickle.dump(self.normalization_stats, f)
            logger.info(f"Saved normalization stats to {stats_path}")
        
        self.layer_dimensions = normalized_dimensions
        self.layer_configs = processed_configs
        self.layer_names = processed_names
        
        logger.info(f"Successfully processed {len(normalized_dimensions)} layers")
        return normalized_dimensions, processed_configs, processed_names
    
    def load_normalization_stats(self, stats_file: Optional[str] = None):
        """Load previously saved normalization statistics.
        
        Args:
            stats_file: Path to stats file (optional)
        """
        if stats_file is None:
            stats_file = self.stats_file
            
        # Get output directory from config, with fallback
        if 'project' in self.config and 'output_dir' in self.config['project']:
            output_dir = self.config['project']['output_dir']
        else:
            output_dir = './experiments/default'
            
        stats_path = Path(output_dir) / stats_file
        
        if stats_path.exists():
            with open(stats_path, 'rb') as f:
                self.normalization_stats = pickle.load(f)
            logger.info(f"Loaded normalization stats from {stats_path}")
        else:
            logger.warning(f"Normalization stats file not found: {stats_path}")

class TimeloopQGPODataset(Dataset):
    """PyTorch Dataset wrapper for Timeloop-QGPO training data."""
    
    def __init__(self, dimensions: List[np.ndarray], configs: List[Dict], names: List[str]):
        self.dimensions = dimensions
        self.configs = configs
        self.names = names
        
    def __len__(self) -> int:
        return len(self.dimensions)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            'dimensions': torch.from_numpy(self.dimensions[idx]).float(),
            'config': self.configs[idx],
            'name': self.names[idx]
        }

def create_dataloader(dataset: TimeloopQGPODataset, config: Dict, shuffle: bool = True) -> DataLoader:
    """Create a DataLoader for the dataset.
    
    Args:
        dataset: TimeloopQGPODataset instance
        config: Configuration dictionary
        shuffle: Whether to shuffle the data
        
    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=config['qgpo']['training']['batch_size'],
        shuffle=shuffle,
        num_workers=config['parallel']['data_workers'],
        prefetch_factor=config['parallel']['prefetch_factor'],
        pin_memory=True
    )

# Example usage and testing
if __name__ == "__main__":
    # Simple test
    import yaml
    
    # Load config
    config_path = "../config/config.yaml"
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    else:
        # Minimal config for testing
        config = {
            'dataset': {
                'soter_path': '/root/Soter',
                'benchmarks_path': '/root/Soter/Benchmarks',
                'dimension_order': ['C', 'K', 'N', 'P', 'Q', 'R', 'S', 'Hdilation', 'Hstride', 'Wdilation', 'Wstride'],
                'normalization': {
                    'method': 'log_standard',
                    'save_stats': True,
                    'stats_file': 'test_stats.pkl'
                }
            },
            'project': {
                'output_dir': '/tmp/timeloop_qgpo_test'
            }
        }
    
    # Test processor
    processor = SoterDatasetProcessor(config)
    
    try:
        dimensions, configs, names = processor.process_workload('deepbench_workload', max_layers=5)
        print(f"Processed {len(dimensions)} layers")
        print(f"Dimension shape: {dimensions[0].shape if dimensions else 'No data'}")
        print(f"Sample layer names: {names[:3] if names else 'No names'}")
        
        # Test dataset
        if dimensions:
            dataset = TimeloopQGPODataset(dimensions, configs, names)
            print(f"Dataset length: {len(dataset)}")
            sample = dataset[0]
            print(f"Sample dimensions shape: {sample['dimensions'].shape}")
            print(f"Sample name: {sample['name']}")
            
    except Exception as e:
        print(f"Test failed: {e}")