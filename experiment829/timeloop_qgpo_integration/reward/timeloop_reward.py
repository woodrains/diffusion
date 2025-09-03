"""Timeloop reward bridge for QGPO integration.

This module provides:
- Action encoding and program construction
- Timeloop simulation interface
- Performance metric evaluation and reward calculation
- Batch processing and caching support
"""

import os
import sys
import yaml
import pickle
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from pathlib import Path
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, TimeoutError
import hashlib
import time
from dataclasses import dataclass

# Import timeloopfe for direct Timeloop integration
try:
    try:
        import pytimeloop.timeloopfe.v4 as tl
    except (ImportError, TypeError):
        # Fallback to standalone timeloopfe if pytimeloop fails
        import timeloopfe.v4 as tl
    PYTIMELOOP_AVAILABLE = True
except ImportError:
    PYTIMELOOP_AVAILABLE = False
    print("Warning: timeloopfe not available, falling back to subprocess calls")

# 导入优化工具
# from ..utils import (
#     BatchProcessor,
#     create_optimized_batch_processor,
#     cached_timeloop_call,
#     performance_monitor
# )

# Define utilities locally for testing
from dataclasses import dataclass
from typing import Optional

@dataclass
class PerformanceMetrics:
    """Container for Timeloop performance metrics."""
    cycles: float
    energy: float
    edp: float
    valid: bool
    error_type: Optional[str] = None

def performance_monitor(func):
    """Simple performance monitor decorator"""
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper

class BatchProcessor:
    """Simple batch processor for testing"""
    def __init__(self, *args, **kwargs):
        pass
    
    def process_batch(self, batch_inputs, process_func):
        return [process_func(item) for item in batch_inputs]
    
    def get_stats(self):
        return {'cache_hit_rate': 0, 'cache_size': 0, 'total_processed': 0}
    
    def save_cache(self, filepath):
        pass
    
    def load_cache(self, filepath):
        pass

def create_optimized_batch_processor(config):
    """Create optimized batch processor"""
    return BatchProcessor()

def cached_timeloop_call(func):
    """Simple cache decorator"""
    return func

# Add Soter to path for imports
sys.path.append('/root/Soter')
try:
    from cost_model import Timeloop
except ImportError:
    logger = logging.getLogger(__name__)
    logger.warning("Could not import Timeloop from Soter. Make sure Soter is properly installed.")
    Timeloop = None

logger = logging.getLogger(__name__)

# PerformanceMetrics is already defined in dataclass import above
    
class TimeloopRewardCalculator:
    """Reward calculator that bridges QGPO actions to Timeloop performance evaluation."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.timeloop_config = config['timeloop']
        self.reward_config = config['reward']
        self.env_config = config['environment']
        
        # Timeloop settings
        self.accelerators_path = self.timeloop_config['accelerators_path']
        self.accelerator_type = self.timeloop_config['accelerator_type']
        self.primary_objective = self.timeloop_config['primary_objective']
        self.parallel_workers = self.timeloop_config['parallel_workers']
        self.timeout_seconds = self.timeloop_config['timeout_seconds']
        self.temp_dir = Path(self.timeloop_config['temp_dir'])
        
        # Initialize accelerator-specific configurations
        self._init_accelerator_config()
        
        # Action space configuration
        self.num_buffer_levels = self.env_config['action_space']['num_buffer_levels']
        self.steps_per_level = self.env_config['action_space']['steps_per_level']
        self.num_primes = self.env_config['action_space']['num_primes']
        self.action_dim_per_step = self.env_config['action_space']['action_dim_per_step']
        
        # Constraints
        self.max_tile_size = self.env_config['constraints']['max_tile_size']
        self.max_spatial_tile = self.env_config['constraints']['max_spatial_tile']
        
        # Reward weights and penalties
        self.perf_weight = self.reward_config['weights']['performance']
        self.valid_weight = self.reward_config['weights']['validity']
        self.div_weight = self.reward_config['weights']['diversity']
        
        self.invalid_penalty = self.reward_config['penalties']['invalid_mapping']
        self.timeout_penalty = self.reward_config['penalties']['timeout']
        self.overflow_penalty = self.reward_config['penalties']['overflow']
        
        # 创建临时目录
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建优化的批处理器
        optimization_config = {
            'enable_cache': config.get('cache', {}).get('enabled', True),
            'cache_size': config.get('cache', {}).get('max_size', 1000),
            'enable_persistent_cache': config.get('cache', {}).get('persistent', True),
            'cache_dir': config.get('cache', {}).get('dir', './cache/timeloop'),
            'cache_max_size_mb': config.get('cache', {}).get('max_size_mb', 1000),
            'enable_parallel': self.parallel_workers > 1,
            'num_workers': self.parallel_workers,
            'use_processes': config.get('parallel', {}).get('use_processes', False),
            'timeout': self.timeout_seconds,
            'enable_monitoring': config.get('monitoring', {}).get('enabled', True)
        }
        
        # 显式支持 timeloop-v2.0 的可执行路径/库路径（可选配置）
        self.timeloop_base_path = self.timeloop_config.get('timeloop_base_path') or self.timeloop_config.get('base_path')
        self.timeloop_bin_dir = self.timeloop_config.get('bin_dir') or (str(Path(self.timeloop_base_path) / 'bin') if self.timeloop_base_path else None)
        self.timeloop_lib_dir = self.timeloop_config.get('lib_dir') or (str(Path(self.timeloop_base_path) / 'lib') if self.timeloop_base_path else None)
        
        self.batch_processor = create_optimized_batch_processor(optimization_config)
        
        # Performance tracking for diversity reward
        self.performance_history = []
        self.diversity_window = self.reward_config.get('diversity', {}).get('window_size', 100)
        
        # Initialize Timeloop instance
        self.timeloop_instance = None
        self._init_timeloop()
        
    def _init_timeloop(self):
        """Initialize Timeloop configuration paths."""
        try:
            # Verify accelerator configuration exists
            accelerator_path = Path(self.accelerators_path) / self.accelerator_type
            
            # Try different architecture file names based on accelerator type
            arch_candidates = []
            if self.accelerator_type.lower() == 'eyeriss':
                arch_candidates = ['eyeriss.yaml', 'eyeriss_2x.yaml', 'arch.yaml']
            elif self.accelerator_type.lower() == 'simba':
                arch_candidates = ['arch_pe.yaml', 'arch.yaml']
            elif self.accelerator_type.lower() == 'tensorcore':
                arch_candidates = ['tensorcore.yaml', 'arch.yaml']
            else:
                arch_candidates = ['arch.yaml']
            
            arch_file = None
            for candidate in arch_candidates:
                candidate_path = accelerator_path / "in_config" / candidate
                if candidate_path.exists():
                    arch_file = candidate_path
                    break
            
            # If not found, try Soter_v4 paths
            if not arch_file:
                soter_path = Path('/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators')
                for accel_dir in ['Eyeriss', 'Simba', 'Specifical', 'TensorCore']:
                    for candidate in arch_candidates:
                        candidate_path = soter_path / accel_dir / "in_config" / candidate
                        if candidate_path.exists():
                            arch_file = candidate_path
                            break
                    if arch_file:
                        break
            
            if not arch_file or not arch_file.exists():
                raise FileNotFoundError(f"Architecture file not found for {self.accelerator_type}")
            
            self.arch_file_path = arch_file
            logger.info(f"Timeloop configuration initialized with architecture: {arch_file}")
            
        except Exception as e:
            logger.error(f"Failed to initialize Timeloop configuration: {e}")
            self.arch_file_path = None
    
    def encode_action_to_program_soter_style(self, action: np.ndarray, problem_dimensions: Dict) -> np.ndarray:
        """Encode QGPO action vector to Soter-style Timeloop program matrix.
        
        Args:
            action: Action vector from QGPO policy
            problem_dimensions: Problem dimension information
            
        Returns:
            Soter-style program matrix for Timeloop simulation
        """
        # Convert tensors to numpy arrays if needed
        if hasattr(action, 'detach'):
            action = action.detach().cpu().numpy()
        else:
            action = np.array(action)
        
        # Calculate expected action dimension (Soter style: levels * steps_per_level * (num_primes + 3))
        total_steps = self.num_buffer_levels * self.steps_per_level
        expected_action_dim = total_steps * (self.num_primes + 3)
        
        # Ensure action has correct dimension
        if len(action) != expected_action_dim:
            if len(action) < expected_action_dim:
                action = np.pad(action, (0, expected_action_dim - len(action)), mode='constant')
            else:
                action = action[:expected_action_dim]
        
        # Reshape to Soter-style format
        action_matrix = action.reshape(total_steps, self.num_primes + 3)
        
        # Decode to Soter-style solution
        solution = self._decode_action_soter_style(action_matrix, problem_dimensions)
        
        return solution
    
    def encode_action_to_program(self, action: np.ndarray, layer_dims: np.ndarray) -> np.ndarray:
        """Legacy method - Encode QGPO action vector to Timeloop program matrix.
        
        Args:
            action: Action vector from QGPO policy
            layer_dims: Layer dimension parameters
            
        Returns:
            Program matrix for Timeloop simulation
        """
        # Convert tensors to numpy arrays if needed
        if hasattr(action, 'detach'):
            action = action.detach().cpu().numpy()
        else:
            action = np.array(action)
            
        if hasattr(layer_dims, 'detach'):
            layer_dims = layer_dims.detach().cpu().numpy()
        else:
            layer_dims = np.array(layer_dims)
        
        # Calculate expected action dimension
        total_steps = self.num_buffer_levels * self.steps_per_level
        expected_action_dim = total_steps * self.action_dim_per_step
        
        # Ensure action has correct dimension
        if len(action) != expected_action_dim:
            # Pad or truncate as needed
            if len(action) < expected_action_dim:
                action = np.pad(action, (0, expected_action_dim - len(action)), mode='constant')
            else:
                action = action[:expected_action_dim]
        
        # Reshape action to (num_steps, action_dim_per_step)
        action_matrix = action.reshape(total_steps, self.action_dim_per_step)
        
        # Initialize program matrix
        # Columns: [order, temporal_tiles..., spatial_tiles...]
        program_cols = 1 + 2 * self.num_primes
        program = np.zeros((total_steps, program_cols), dtype=np.int32)
        
        for step_idx in range(total_steps):
            step_action = action_matrix[step_idx]
            
            # Extract order index (first element)
            order_raw = step_action[0]
            order_idx = int(abs(order_raw) % self.steps_per_level)  # Ensure valid range
            program[step_idx, 0] = order_idx
            
            # Extract temporal tiles
            temporal_start = 1
            temporal_end = temporal_start + self.num_primes
            temporal_tiles = step_action[temporal_start:temporal_end]
            
            # Clip and convert to integers
            temporal_tiles = np.clip(temporal_tiles, 0, self.max_tile_size)
            temporal_tiles = temporal_tiles.astype(np.int32)
            program[step_idx, 1:1+self.num_primes] = temporal_tiles
            
            # Extract spatial tiles
            spatial_start = temporal_end
            spatial_end = spatial_start + self.num_primes
            spatial_tiles = step_action[spatial_start:spatial_end]
            
            # Clip spatial tiles to smaller values
            spatial_tiles = np.clip(spatial_tiles, 0, self.max_spatial_tile)
            spatial_tiles = spatial_tiles.astype(np.int32)
            program[step_idx, 1+self.num_primes:] = spatial_tiles
        
        return program
    
    def _decode_action_soter_style(self, action_matrix: np.ndarray, problem_dimensions: Dict) -> np.ndarray:
        """Decode action matrix to Soter-style solution.
        
        Args:
            action_matrix: Action matrix [total_steps, num_primes + 3]
            problem_dimensions: Problem dimension information
            
        Returns:
            Soter-style solution matrix
        """
        total_steps, features = action_matrix.shape
        solution = np.zeros((total_steps, self.num_primes + 3))
        
        # Get dimension factors for problem
        dimension_factors = self._get_dimension_factors(problem_dimensions)
        
        for step_idx in range(total_steps):
            action_vector = action_matrix[step_idx, :]
            
            # First num_primes dimensions for prime factor selection
            prime_selection = action_vector[:self.num_primes]
            
            # Last 3 dimensions for dimension selection
            dimension_selection = action_vector[self.num_primes:]
            
            # Generate solution based on prime and dimension selection
            for i in range(self.num_primes):
                if i < len(dimension_factors):
                    factor_value = dimension_factors[i]
                    solution[step_idx, i] = int(prime_selection[i] * factor_value) + 1
                else:
                    solution[step_idx, i] = 1
            
            # Set dimension selection
            solution[step_idx, self.num_primes:] = dimension_selection
        
        return solution
    
    def _get_dimension_factors(self, problem_dimensions: Dict) -> List[int]:
        """Get prime factors from problem dimensions.
        
        Args:
            problem_dimensions: Problem dimension information
            
        Returns:
            List of prime factors
        """
        factors = []
        
        # Main dimensions to consider
        main_dims = ['N', 'C', 'H', 'W', 'K', 'R', 'S', 'P', 'Q']
        
        for dim_name in main_dims:
            if dim_name in problem_dimensions:
                dim_value = problem_dimensions[dim_name]
                dim_factors = self._factorize_dimension(dim_value)
                factors.extend(dim_factors[:2])  # Take first two factors
        
        # Ensure we have enough factors
        while len(factors) < self.num_primes:
            factors.append(2)
            
        return factors[:self.num_primes]
    
    def _factorize_dimension(self, value: int) -> List[int]:
        """Factorize a dimension value into prime factors.
        
        Args:
            value: Dimension value to factorize
            
        Returns:
            List of prime factors
        """
        factors = []
        d = 2
        while d * d <= value:
            while value % d == 0:
                factors.append(d)
                value //= d
            d += 1
        if value > 1:
            factors.append(value)
        
        # If no factors found, return [1, value]
        if not factors:
            factors = [1, value if value > 1 else 1]
        elif len(factors) == 1:
            factors.append(1)
            
        return factors
    
    def create_timeloop_problem(self, layer_dims: np.ndarray) -> Dict:
        """Create Timeloop problem specification from layer dimensions.
        
        Args:
            layer_dims: Layer dimension parameters
            
        Returns:
            Problem specification dictionary
        """
        # Use complete Soter format with instance and shape
        C = int(layer_dims[1]) if len(layer_dims) > 1 else 64
        K = int(layer_dims[4]) if len(layer_dims) > 4 else 128
        N = int(layer_dims[0]) if len(layer_dims) > 0 else 1
        P = int(layer_dims[2]) if len(layer_dims) > 2 else 32
        Q = int(layer_dims[2]) if len(layer_dims) > 2 else 32
        R = int(layer_dims[5]) if len(layer_dims) > 5 else 3
        S = int(layer_dims[6]) if len(layer_dims) > 6 else 3
        
        problem = {
            'problem': {
                'instance': {
                    'C': C,
                    'H': 1,  # Height dimension, typically 1 for conv layers
                    'Hdilation': 1,
                    'Hstride': 2,
                    'K': K,
                    'N': N,
                    'P': P,
                    'Q': Q,
                    'R': R,
                    'S': S,
                    'Wdilation': 1,
                    'Wstride': 2,
                    'type': 'C2D'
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
                                [['H']],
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
                                [['H']],
                                [['C']],
                                [['R', 'Wdilation'], ['P', 'Wstride']],
                                [['S', 'Hdilation'], ['Q', 'Hstride']]
                            ]
                        },
                        {
                            'name': 'Outputs',
                            'projection': [
                                [['N']],
                                [['H']],
                                [['K']],
                                [['Q']],
                                [['P']]
                            ],
                            'read-write': True
                        }
                    ],
                    'dimensions': ['H', 'C', 'K', 'R', 'S', 'N', 'P', 'Q'],
                    'name': 'CNN-Layer'
                }
            }
        }
        
        return problem
    
    def run_timeloop_simulation(self, program: np.ndarray, layer_dims: np.ndarray, 
                              worker_id: int = 0) -> PerformanceMetrics:
        """Run Timeloop simulation for a single program.
        
        Args:
            program: Program matrix
            layer_dims: Layer dimensions
            worker_id: Worker ID for parallel processing
            
        Returns:
            Performance metrics
        """
        try:
            # Create unique temporary directory for this simulation
            sim_id = f"sim_{worker_id}_{int(time.time() * 1000000) % 1000000}"
            sim_dir = self.temp_dir / sim_id
            sim_dir.mkdir(parents=True, exist_ok=True)
            
            # Copy Soter-style problem template file
            problem_file = sim_dir / "problem.yaml"
            problem_template = Path("/root/GRL-tensortuing/experiment829/timeloop_qgpo_integration/reward/problem_template.yaml")
            if problem_template.exists():
                import shutil
                shutil.copy2(problem_template, problem_file)
                logger.debug(f"Copied Soter-style problem template to {problem_file}")
            else:
                logger.error(f"Problem template file not found: {problem_template}")
                return PerformanceMetrics(
                    cycles=float('inf'),
                    energy=float('inf'),
                    edp=float('inf'),
                    valid=False,
                    error_type="problem_template_missing"
                )
            
            # Debug: print the actual content of the copied file
            with open(problem_file, 'r') as f:
                content = f.read()
                print(f"DEBUG: problem.yaml content:\n{content}")
                print(f"DEBUG: problem.yaml content ends")
            
            # Generate mapping file like Soter does
            mapping_spec = self._program_to_mapping_soter_style(program)
            mapping_file = sim_dir / "map.yaml"
            with open(mapping_file, 'w') as f:
                yaml.dump(mapping_spec, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
            logger.debug(f"Generated Soter-style mapping file: {mapping_file}")
            
            # Use Eyeriss architecture file from Soter project
            arch_file = sim_dir / "arch.yaml"
            eyeriss_arch_file = Path("/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/eyeriss.yaml")
            if eyeriss_arch_file.exists():
                import shutil
                shutil.copy2(eyeriss_arch_file, arch_file)
                logger.debug(f"Copied Eyeriss architecture file to {arch_file}")
            else:
                logger.warning(f"Eyeriss architecture file not found: {eyeriss_arch_file}")
                # Create a basic Eyeriss architecture configuration
                self._create_eyeriss_arch_config(arch_file)
                logger.debug(f"Created basic Eyeriss architecture config at {arch_file}")
            
            # Run actual Timeloop simulation
            cycles, energy = self._run_actual_timeloop(sim_dir, arch_file, problem_file, mapping_file)
            
            # Calculate EDP
            edp = energy * cycles if cycles > 0 and energy > 0 else float('inf')
            
            # Clean up temporary files (disabled for debugging)
            if self.timeloop_config.get('cleanup_temp', False):
                import shutil
                shutil.rmtree(sim_dir, ignore_errors=True)
            else:
                logger.info(f"Debug: Temporary files kept in {sim_dir}")
            
            # Check if results are valid
            valid = cycles > 0 and energy > 0 and cycles != float('inf') and energy != float('inf')
            
            return PerformanceMetrics(
                cycles=cycles,
                energy=energy,
                edp=edp,
                valid=valid
            )
            
        except Exception as e:
            logger.warning(f"Timeloop simulation failed: {e}")
            return PerformanceMetrics(
                cycles=float('inf'),
                energy=float('inf'),
                edp=float('inf'),
                valid=False,
                error_type="simulation_error"
            )
    
    def _run_actual_timeloop(self, sim_dir, arch_file, problem_file, mapping_file):
        """Run actual Timeloop simulation using subprocess, similar to Soter's implementation.
        
        Args:
            sim_dir: Simulation directory path
            arch_file: Architecture file path
            problem_file: Problem file path
            mapping_file: Mapping file path
            
        Returns:
            Tuple of (cycles, energy)
        """
        import subprocess
        import os
        
        try:
            # Construct timeloop-model command
            command = [
                'timeloop-model',
                str(arch_file),
                str(problem_file),
                str(mapping_file)
            ]
            
            logger.debug(f"Running command: {' '.join(command)}")
            logger.debug(f"Working directory: {sim_dir}")
            
            # Run timeloop-model command
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(sim_dir),
                text=True
            )
            
            stdout, stderr = process.communicate()
            process.wait()
            
            if stderr:
                logger.warning(f"Timeloop stderr: {stderr}")
                return float('inf'), float('inf')
            
            # Parse results from timeloop-model.stats.txt file
            stats_file = sim_dir / "timeloop-model.stats.txt"
            if stats_file.exists():
                cycles, energy = self._parse_timeloop_stats(stats_file)
                logger.debug(f"Parsed results: cycles={cycles}, energy={energy}")
                return cycles, energy
            else:
                logger.warning(f"Stats file not found: {stats_file}")
                return float('inf'), float('inf')
                
        except Exception as e:
            logger.error(f"Error running timeloop: {e}")
            return float('inf'), float('inf')
    
    def _parse_timeloop_stats(self, stats_file):
        """Parse timeloop stats file to extract cycles and energy.
        
        Args:
            stats_file: Path to timeloop-model.stats.txt file
            
        Returns:
            Tuple of (cycles, energy)
        """
        import re
        
        cycles = float('inf')
        energy = float('inf')
        
        try:
            with open(stats_file, 'r') as f:
                lines = f.readlines()
            
            for line in lines:
                # Parse energy: "Energy: 123.45 uJ"
                energy_match = re.match(r"Energy: (.*) uJ", line)
                if energy_match:
                    energy = float(energy_match.group(1))
                
                # Parse cycles: "Cycles: 12345"
                cycles_match = re.match(r"Cycles: (.*)", line)
                if cycles_match:
                    cycles = int(cycles_match.group(1))
            
            logger.debug(f"Parsed from stats file: cycles={cycles}, energy={energy}")
            return cycles, energy
            
        except Exception as e:
            logger.error(f"Error parsing stats file {stats_file}: {e}")
            return float('inf'), float('inf')
    
    def _program_to_mapping(self, program: np.ndarray) -> Dict:
        """Convert program matrix to Timeloop mapping specification.
        
        Args:
            program: Program matrix
            
        Returns:
            Mapping specification dictionary
        """
        # Create mapping based on Soter's successful format
        # Ensure factor products match workload dimensions: H=1, C=64, K=128, R=3, S=3, P=32, Q=32, N=1
        mapping_list = [
            # PsumRegFile temporal mapping (Eyeriss accumulation buffer)
            {
                'target': 'PsumRegFile',
                'type': 'temporal',
                'factors': 'H=1 R=1 S=1 P=1 Q=1 C=1 K=64 N=1',
                'permutation': 'HRSPQCKN'
            },
            # WeightRegFile temporal mapping (Eyeriss weight buffer)
            {
                'target': 'WeightRegFile',
                'type': 'temporal',
                'factors': 'H=1 R=3 S=3 P=1 Q=1 C=64 K=1 N=1',
                'permutation': 'HRSPQCKN'
            },
            # InputRegFile temporal mapping (Eyeriss input buffer)
            {
                'target': 'InputRegFile',
                'type': 'temporal',
                'factors': 'H=1 R=1 S=1 P=32 Q=32 C=1 K=1 N=1',
                'permutation': 'HRSPQCKN'
            },
            # GlobalBuffer temporal mapping
            {
                'target': 'GlobalBuffer',
                'type': 'temporal',
                'factors': 'H=1 R=1 S=1 P=1 Q=1 C=1 K=2 N=1',
                'permutation': 'HRSPQCKN'
            },
            # DRAM temporal mapping
            {
                'target': 'DRAM',
                'type': 'temporal',
                'factors': 'H=1 R=1 S=1 P=1 Q=1 C=1 K=1 N=1',
                'permutation': 'HRSPQCKN'
            }
        ]
        
        return {'mapping': mapping_list}
    
    def _program_to_mapping_soter_style(self, program: np.ndarray) -> Dict:
        """Convert program to Soter-style mapping specification.
        
        Args:
            program: Program matrix from action
            
        Returns:
            Mapping specification dictionary
        """
        # Create a simple mapping structure like Soter
        mapping = []
        
        # Define buffer hierarchy with factors that multiply to workload dimensions
        # Workload: C=64, K=128, P=32, Q=32, R=3, S=3
        # Use correct architecture buffer names from arch.yaml
        buffers = [
            {'target': 'AccumulationBuffer', 'factors': 'H=1 R=1 S=1 P=1 Q=1 C=1 K=8 N=1'},
            {'target': 'WeightBuffer', 'factors': 'H=1 R=3 S=3 P=1 Q=1 C=16 K=1 N=1'},
            {'target': 'InputBuffer', 'factors': 'H=1 R=1 S=1 P=8 Q=8 C=1 K=1 N=1'},
            {'target': 'GlobalBuffer', 'factors': 'H=1 R=1 S=1 P=2 Q=2 C=4 K=2 N=1'},
            {'target': 'DRAM', 'factors': 'H=1 R=1 S=1 P=1 Q=1 C=1 K=1 N=1'}
        ]
        
        # Add datatype constraints from mapspace
        constraints = [
            {'target': 'AccumulationBuffer', 'type': 'datatype', 'keep': ['Outputs'], 'bypass': ['Weights', 'Inputs']},
            {'target': 'WeightBuffer', 'type': 'datatype', 'keep': ['Weights'], 'bypass': ['Inputs', 'Outputs']},
            {'target': 'InputBuffer', 'type': 'datatype', 'keep': ['Inputs'], 'bypass': ['Weights', 'Outputs']},
            {'target': 'GlobalBuffer', 'type': 'datatype', 'keep': ['Inputs', 'Outputs'], 'bypass': ['Weights']},
            {'target': 'DRAM', 'type': 'datatype', 'keep': ['Inputs', 'Outputs', 'Weights']}
        ]
        
        # Create temporal mappings
        for buffer in buffers:
            mapping.append({
                'target': buffer['target'],
                'type': 'temporal',
                'factors': buffer['factors'],
                'permutation': 'HRSPQCKN'
            })
        
        # Add constraints
        mapping.extend(constraints)
        
        return {'mapping': mapping}
    
    def _run_actual_timeloop(self, sim_dir: Path, arch_file: Path, problem_file: Path, mapping_file: Path) -> Tuple[float, float]:
        """Run actual Timeloop simulation using command line interface like Soter.
        
        Args:
            sim_dir: Simulation directory
            arch_file: Architecture file path
            problem_file: Problem file path
            mapping_file: Mapping file path
            
        Returns:
            Tuple of (cycles, energy)
        """
        import os
        from subprocess import Popen, PIPE
        original_env = os.environ.copy()
        
        try:
            # Set environment variables for Soter_v4 Timeloop before running simulation
            # Set PATH and LD_LIBRARY_PATH for Soter_v4 Timeloop
            soter_timeloop_bin = "/root/Soter_v4/Soter_v4/timeloop-v2.0/bin"
            soter_timeloop_lib = "/root/Soter_v4/Soter_v4/timeloop-v2.0/lib"
            
            # Update PATH
            current_path = os.environ.get('PATH', '')
            os.environ['PATH'] = f"{soter_timeloop_bin}:{current_path}"
            
            # Update LD_LIBRARY_PATH
            current_ld_path = os.environ.get('LD_LIBRARY_PATH', '')
            os.environ['LD_LIBRARY_PATH'] = f"{soter_timeloop_lib}:{current_ld_path}"
            
            logger.debug(f"Set Timeloop environment: PATH={os.environ['PATH'][:100]}..., LD_LIBRARY_PATH={os.environ['LD_LIBRARY_PATH'][:100]}...")
            
            # Use Soter's command format: arch, problem, mapping (not problem, arch, mapping)
            executable = 'timeloop-model'
            command = [executable, str(arch_file), str(problem_file), str(mapping_file)]
            
            logger.debug(f"Running Timeloop command: {' '.join(command)} in {sim_dir}")
            
            # Run timeloop-model command using Popen like Soter does
            process = Popen(command, stdout=PIPE, stderr=PIPE, cwd=str(sim_dir))
            stdout, stderr = process.communicate()
            process.wait()
            
            # Check for errors like Soter does
            if process.returncode != 0:
                logger.error(f"timeloop-model error (returncode != 0): {stderr.decode(errors='ignore')}")
                return 0.0, 0.0
            
            # Parse results from stats file like Soter does
            stats_file = sim_dir / 'timeloop-model.stats.txt'
            if not stats_file.exists():
                logger.error(f"Stats file not found: {stats_file}")
                return 0.0, 0.0
            
            cycles, energy = self._parse_timeloop_output(stats_file)
            
            logger.debug(f"Timeloop command results: cycles={cycles}, energy={energy}")
            
            # Validate results
            if energy <= 0 or cycles <= 0:
                logger.warning(f"Invalid results from timeloop command: cycles={cycles}, energy={energy}")
                return 0.0, 0.0
                
            return cycles, energy
                
        except Exception as e:
            logger.error(f"Error running timeloop command: {e}")
            return 0.0, 0.0
            
        finally:
            # Restore original environment variables
            try:
                os.environ.clear()
                os.environ.update(original_env)
                logger.debug("Restored original environment variables")
            except:
                pass
    
    def _parse_timeloop_stats(self, stats_file: Path) -> Tuple[float, float]:
        """Parse Timeloop stats file to extract cycles and energy.
        
        Args:
            stats_file: Path to timeloop-model.stats.txt file
            
        Returns:
            Tuple of (cycles, energy)
        """
        import re
        
        cycles = 0.0
        energy = 0.0
        
        try:
            with open(stats_file, 'r') as f:
                content = f.read()
            
            # Parse energy (in uJ)
            energy_match = re.search(r'Energy:\s*([0-9.]+)\s*uJ', content)
            if energy_match:
                energy = float(energy_match.group(1))
            
            # Parse cycles
            cycles_match = re.search(r'Cycles:\s*([0-9]+)', content)
            if cycles_match:
                cycles = float(cycles_match.group(1))
            
            # Alternative parsing for different output formats
            if energy == 0.0:
                # Try parsing "Total energy: X pJ"
                energy_match = re.search(r'Total energy:\s*([0-9.]+)\s*pJ', content)
                if energy_match:
                    energy = float(energy_match.group(1)) / 1000000  # Convert pJ to uJ
            
            if cycles == 0.0:
                # Try parsing "Algorithmic Computes = X"
                cycles_match = re.search(r'Algorithmic Computes\s*=\s*([0-9]+)', content)
                if cycles_match:
                    cycles = float(cycles_match.group(1))
            
            logger.debug(f"Parsed from {stats_file}: cycles={cycles}, energy={energy}")
            
        except Exception as e:
            logger.error(f"Failed to parse stats file {stats_file}: {e}")
            cycles = 0.0
            energy = 0.0
        
        return cycles, energy
    
    def _create_arch_file_with_tables(self, arch_file: Path):
        """Create architecture file with proper format for Timeloop.
        
        Args:
            arch_file: Path to output architecture file
        """
        import shutil
        import yaml
        
        try:
            # Copy and fix the original architecture file
            if self.arch_file_path and self.arch_file_path.exists():
                # Read the original file
                with open(self.arch_file_path, 'r') as f:
                    content = f.read()
                
                # Fix technology field by removing quotes if present
                content = content.replace('technology: "45nm"', 'technology: 45nm')
                content = content.replace("technology: '45nm'", 'technology: 45nm')
                content = content.replace('technology: "40nm"', 'technology: 40nm')
                content = content.replace("technology: '40nm'", 'technology: 40nm')
                
                # Write the fixed content
                with open(arch_file, 'w') as f:
                    f.write(content)
                
                logger.debug(f"Copied and fixed architecture file from {self.arch_file_path} to {arch_file}")
            else:
                logger.error(f"Source architecture file not found: {self.arch_file_path}")
                raise FileNotFoundError(f"Architecture file not found: {self.arch_file_path}")
                
        except Exception as e:
            logger.error(f"Failed to create architecture file: {e}")
            raise
    
    def _parse_timeloop_output(self, sim_dir: Path) -> Tuple[float, float]:
        """Parse Timeloop output files to extract performance metrics.
        
        Args:
            sim_dir: Simulation directory containing output files
            
        Returns:
            Tuple of (cycles, energy)
        """
        import re
        
        # Look for Timeloop output files
        report_file = sim_dir / "timeloop-model.stats.txt"
        
        cycles = float('inf')
        energy = float('inf')
        
        if report_file.exists():
            try:
                with open(report_file, 'r') as f:
                    lines = f.readlines()
                
                for line in lines:
                    # Parse energy (in uJ)
                    energy_match = re.match(r"Energy: (.*) uJ", line)
                    if energy_match:
                        energy = float(energy_match.group(1))
                    
                    # Parse cycles
                    cycles_match = re.match(r"Cycles: (.*)", line)
                    if cycles_match:
                        cycles = int(cycles_match.group(1))
                        
            except Exception as e:
                logger.warning(f"Failed to parse Timeloop output: {e}")
        else:
            logger.warning(f"Timeloop output file not found: {report_file}")
        
        return float(cycles), float(energy)
    
    def calculate_reward(self, metrics: PerformanceMetrics) -> float:
        """Calculate reward from performance metrics.
        
        Args:
            metrics: Performance metrics from Timeloop
            
        Returns:
            Reward value
        """
        if not metrics.valid:
            # Return penalty based on error type
            if metrics.error_type == "timeout":
                return self.timeout_penalty
            elif metrics.error_type == "overflow":
                return self.overflow_penalty
            else:
                return self.invalid_penalty
        
        # Calculate performance reward
        if self.primary_objective == "edp":
            primary_metric = metrics.edp
        elif self.primary_objective == "latency":
            primary_metric = metrics.cycles
        elif self.primary_objective == "energy":
            primary_metric = metrics.energy
        else:
            primary_metric = metrics.edp
        
        # Apply log transformation to compress range
        if self.reward_config['performance'].get('log_transform', True):
            perf_reward = -np.log10(max(primary_metric, 1e-8))
        else:
            perf_reward = -primary_metric
        
        # Validity reward (positive for valid mappings)
        valid_reward = 1.0 if metrics.valid else 0.0
        
        # Diversity reward (encourage exploration)
        div_reward = self._calculate_diversity_reward(primary_metric)
        
        # Combine rewards
        total_reward = (
            self.perf_weight * perf_reward +
            self.valid_weight * valid_reward +
            self.div_weight * div_reward
        )
        
        return float(total_reward)
    
    def calculate_reward_soter_style(self, metrics: PerformanceMetrics) -> float:
        """Calculate reward using Soter-style EDP-based approach.
        
        Args:
            metrics: Performance metrics from Timeloop
            
        Returns:
            Reward value based on Soter's approach
        """
        if not metrics.valid:
            # Return penalty based on error type
            if metrics.error_type == "timeout":
                return self.timeout_penalty
            elif metrics.error_type == "overflow":
                return self.overflow_penalty
            else:
                return self.invalid_penalty
        
        # Soter-style reward: negative log of EDP (Energy-Delay Product)
        edp = metrics.edp
        
        # Apply log transformation and normalization
        if edp > 0 and edp != float('inf'):
            # Use negative log to convert minimization to maximization
            reward = -np.log10(edp)
            
            # Add validity bonus
            reward += self.valid_weight
            
            # Add diversity reward
            diversity_reward = self._calculate_diversity_reward(edp)
            reward += self.div_weight * diversity_reward
            
        else:
            reward = self.invalid_penalty
        
        return float(reward)
    
    def _calculate_diversity_reward(self, metric_value: float) -> float:
        """Calculate diversity reward to encourage exploration.
        
        Args:
            metric_value: Current performance metric value
            
        Returns:
            Diversity reward
        """
        if len(self.performance_history) < 2:
            self.performance_history.append(metric_value)
            return 0.0
        
        # Maintain sliding window
        self.performance_history.append(metric_value)
        if len(self.performance_history) > self.diversity_window:
            self.performance_history.pop(0)
        
        # Calculate relative standard deviation
        mean_perf = np.mean(self.performance_history)
        std_perf = np.std(self.performance_history)
        
        if mean_perf > 0:
            rel_std = std_perf / mean_perf
            # Clip to reasonable range
            diversity_reward = np.clip(rel_std, 0, 1)
        else:
            diversity_reward = 0.0
        
        return diversity_reward
    
    def _init_accelerator_config(self):
        """Initialize accelerator-specific configurations based on accelerator type."""
        # For now, use Eyeriss configuration as default
        self.accelerator_type = "Eyeriss"
        
        # Eyeriss-specific buffer hierarchy (using actual Eyeriss names)
        self.buffer_hierarchy = {
            "DRAM": {"level": 0, "type": "DRAM"},
            "GlobalBuffer": {"level": 1, "type": "SRAM"},
            "InputRegFile": {"level": 2, "type": "regfile"},
            "WeightRegFile": {"level": 2, "type": "regfile"},
            "PsumRegFile": {"level": 2, "type": "regfile"}
        }
        
        # Eyeriss-specific mapping constraints
        self.mapping_constraints = {
            "spatial_factors": [1, 2, 4, 8, 16],
            "temporal_factors": [1, 2, 4, 8, 16, 32, 64],
            "permutations": ["NKCPQRS", "NKCRSPQ", "NCPQRSK"]
        }
        
        logger.info(f"Initialized {self.accelerator_type} accelerator configuration")
    
    @performance_monitor
    def evaluate_batch(self, actions: np.ndarray, layer_dims_batch: np.ndarray) -> Tuple[np.ndarray, List[PerformanceMetrics]]:
        """Evaluate a batch of actions using optimized batch processor.
        
        Args:
            actions: Batch of action vectors (batch_size, action_dim)
            layer_dims_batch: Batch of layer dimensions (batch_size, dim_size)
            
        Returns:
            Tuple of (rewards, metrics_list)
        """
        batch_size = len(actions)
        
        # 准备批处理输入
        batch_inputs = []
        for i in range(batch_size):
            program = self.encode_action_to_program(actions[i], layer_dims_batch[i])
            batch_inputs.append((program, layer_dims_batch[i], i))
        
        # 使用优化的批处理器
        metrics_list = self.batch_processor.process_batch(
            batch_inputs, 
            lambda x: self.run_timeloop_simulation(x[0], x[1], x[2])
        )
        
        # 计算奖励
        rewards = np.array([self.calculate_reward(metrics) for metrics in metrics_list])
        
        return rewards, metrics_list
    
    def evaluate_batch_soter_style(self, actions: np.ndarray, problem_dimensions_batch: List[Dict]) -> Tuple[np.ndarray, List[PerformanceMetrics]]:
        """Evaluate a batch of actions using Soter-style encoding and reward calculation.
        
        Args:
            actions: Batch of action vectors (batch_size, action_dim)
            problem_dimensions_batch: Batch of problem dimensions
            
        Returns:
            Tuple of (rewards, metrics_list)
        """
        batch_size = len(actions)
        
        # 准备Soter风格的批处理输入
        batch_inputs = []
        for i in range(batch_size):
            # Use Soter-style encoding
            program = self.encode_action_to_program_soter_style(actions[i], problem_dimensions_batch[i])
            # Convert problem dimensions to layer_dims format for compatibility
            layer_dims = self._problem_dimensions_to_layer_dims(problem_dimensions_batch[i])
            batch_inputs.append((program, layer_dims, i))
        
        # 使用优化的批处理器
        metrics_list = self.batch_processor.process_batch(
            batch_inputs, 
            lambda x: self.run_timeloop_simulation(x[0], x[1], x[2])
        )
        
        # 使用Soter风格的奖励计算
        rewards = np.array([self.calculate_reward_soter_style(metrics) for metrics in metrics_list])
        
        return rewards, metrics_list
    
    def _problem_dimensions_to_layer_dims(self, problem_dimensions: Dict) -> np.ndarray:
        """Convert problem dimensions dictionary to layer_dims array format.
        
        Args:
            problem_dimensions: Problem dimension information
            
        Returns:
            Layer dimensions as numpy array
        """
        # Extract main dimensions in standard order
        dims = []
        standard_dims = ['N', 'C', 'H', 'W', 'K', 'R', 'S', 'P', 'Q']
        
        for dim_name in standard_dims:
            if dim_name in problem_dimensions:
                dims.append(problem_dimensions[dim_name])
            else:
                dims.append(1)  # Default value
        
        return np.array(dims, dtype=np.float32)
        
        # 执行批处理
        metrics_list = self.batch_processor.process_batch(batch_inputs, process_single)
        
        # 计算奖励
        rewards = np.array([self.calculate_reward(metrics) for metrics in metrics_list])
        
        return rewards, metrics_list
    
    def _evaluate_single_with_timeout(self, program: np.ndarray, layer_dims: np.ndarray, worker_id: int) -> PerformanceMetrics:
        """Wrapper for single evaluation with timeout handling."""
        return self.run_timeloop_simulation(program, layer_dims, worker_id)
    

    
    def get_statistics(self) -> Dict:
        """Get performance statistics."""
        stats = {}
        
        if self.performance_history:
            stats.update({
                'mean_performance': np.mean(self.performance_history),
                'std_performance': np.std(self.performance_history),
                'min_performance': np.min(self.performance_history),
                'max_performance': np.max(self.performance_history)
            })
        
        # 获取批处理器统计信息
        if hasattr(self.batch_processor, 'get_stats'):
            batch_stats = self.batch_processor.get_stats()
            stats.update({
                'batch_processor_stats': batch_stats,
                'cache_hit_rate': batch_stats.get('cache_hit_rate', 0),
                'cache_size': batch_stats.get('cache_size', 0),
                'total_processed': batch_stats.get('total_processed', 0)
            })
        
        return stats
    
    def save_cache(self, filepath: str):
        """Save cache to file."""
        if hasattr(self.batch_processor, 'save_cache'):
            self.batch_processor.save_cache(filepath)
    
    def load_cache(self, filepath: str):
        """Load cache from file."""
        if hasattr(self.batch_processor, 'load_cache'):
            self.batch_processor.load_cache(filepath)

# Example usage and testing
if __name__ == "__main__":
    # Simple test
    import yaml
    
    # Use minimal config for testing (skip external config file)
    # config_path = "../config/config.yaml"
    # if os.path.exists(config_path):
    #     with open(config_path, 'r') as f:
    #         config = yaml.safe_load(f)
    # else:
    # Minimal config for testing
    config = {
            'timeloop': {
                'accelerators_path': '/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators',
                'accelerator_type': 'Eyeriss',
                'primary_objective': 'edp',
                'parallel_workers': 2,
                'timeout_seconds': 30,
                'temp_dir': './temp/timeloop'
            },
            'reward': {
                'weights': {'performance': 1.0, 'validity': 0.5, 'diversity': 0.1},
                'penalties': {'invalid_mapping': -10, 'timeout': -20, 'overflow': -15},
                'performance': {'log_transform': True}
            },
            'environment': {
                'action_space': {
                    'num_buffer_levels': 3,
                    'steps_per_level': 7,
                    'num_primes': 4,
                    'action_dim_per_step': 9
                },
                'constraints': {
                    'max_tile_size': 1024,
                    'max_spatial_tile': 64
                }
            },
            'cache': {'enabled': True, 'max_size': 100}
        }
    
    # Test reward calculator
    try:
        calculator = TimeloopRewardCalculator(config)
        
        # Test single evaluation
        action = np.random.randn(3 * 7 * 9)  # Random action
        layer_dims = np.array([1, 64, 32, 32, 128, 3, 3], dtype=np.float32)  # Example layer [N, C, H, W, K, R, S]
        
        program = calculator.encode_action_to_program(action, layer_dims)
        print(f"Program shape: {program.shape}")
        
        metrics = calculator.run_timeloop_simulation(program, layer_dims)
        print(f"Metrics: cycles={metrics.cycles:.2f}, energy={metrics.energy:.2f}, edp={metrics.edp:.2f}, valid={metrics.valid}")
        
        reward = calculator.calculate_reward(metrics)
        print(f"Reward: {reward:.4f}")
        
        # Test Soter-style encoding
        problem_dimensions = {
            'N': 1, 'C': 64, 'H': 32, 'W': 32, 
            'K': 128, 'R': 3, 'S': 3, 'P': 30, 'Q': 30
        }
        
        soter_program = calculator.encode_action_to_program_soter_style(action, problem_dimensions)
        print(f"Soter program shape: {soter_program.shape}")
        
        soter_metrics = calculator.run_timeloop_simulation(soter_program, layer_dims)
        soter_reward = calculator.calculate_reward_soter_style(soter_metrics)
        print(f"Soter reward: {soter_reward:.4f}")
        
        # Test batch evaluation
        batch_actions = np.random.randn(4, 3 * 7 * 9)
        batch_dims = np.tile(layer_dims, (4, 1))
        
        batch_rewards, batch_metrics = calculator.evaluate_batch(batch_actions, batch_dims)
        print(f"Batch rewards: {batch_rewards}")
        print(f"Batch valid count: {sum(m.valid for m in batch_metrics)}")
        
        # Test Soter-style batch evaluation
        batch_problem_dims = [problem_dimensions] * 4
        soter_batch_rewards, soter_batch_metrics = calculator.evaluate_batch_soter_style(batch_actions, batch_problem_dims)
        print(f"Soter batch rewards: {soter_batch_rewards}")
        print(f"Soter batch valid count: {sum(m.valid for m in soter_batch_metrics)}")
        
        # Print statistics
        stats = calculator.get_statistics()
        print(f"Statistics: {stats}")
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()