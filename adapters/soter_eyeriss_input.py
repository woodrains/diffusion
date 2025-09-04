import os
import sys
import copy
import numpy as np
from typing import Dict, Tuple

# 将 Eyeriss 源加入路径以复用 timeloop_env
EYR_ROOT = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/src"
if EYR_ROOT not in sys.path:
    sys.path.append(EYR_ROOT)

from timeloop_env import TimeloopEnv  # type: ignore


class EyerissStateBuilder:
    """
    构造与Soter Transformer策略一致的初始状态输入：
    返回的字段包括：
      - trg_seq, trg_mask, order_mask, tile_remain_budgets, tile_masks, parallel_mask, mode, cur_buffer_level, trg_seq_disorder
    这些张量/数组的形状与env.Environment.reset()一致，但不依赖其实现（避免pdb）。
    """

    def __init__(self, in_config_dir: str, arch_file: str = "arch", use_sparse: bool = True, density: Dict = None, batch_size: int = 1):
        self.in_config_dir = in_config_dir
        self.arch_file = arch_file
        self.use_sparse = use_sparse
        self.density = density if density is not None else {"Weights": 1, "Inputs": 1, "Outputs": 1}
        self.batch_size = batch_size
        # 仅用 TimeloopEnv 获取维度、素数分解、缓冲层数等
        self._tle = TimeloopEnv(config_path="./tmp/ignore", in_config_dir=in_config_dir, arch_file=arch_file, debug=False, use_sparse=use_sparse, density=self.density)
        self.num_buf_levels = self._tle.get_num_buffer_levels()
        self.buffer_size_list = self._tle.get_buffer_size_list()
        self.buf_spmap_cstr = self._tle.get_buffer_spmap_cstr()
        self.buffers_with_spmap = list(self._tle.get_buffers_with_spmap())
        self.dimension, self.dimension_prime, self.prime2idx = self._tle.get_dimension_primes()
        self.num_primes = len(self.prime2idx.keys())

        # 与env.py保持一致
        self.dim_note = ['N', 'K', 'C', 'P', 'Q', 'R', 'S']
        self.parallizable_dim_note = ['N', 'K', 'C', 'P', 'Q']
        self.steps_per_level = 7
        self.total_steps = self.num_buf_levels * self.steps_per_level
        self.start_level_order = 0
        self.cur_buffer_level = self._level_order()[self.start_level_order]
        self.mode = (self.cur_buffer_level - 1) * self.steps_per_level
        self.max_tile = 30

    def _level_order(self):
        # 与env.py当前默认一致
        return [4, 5, 1, 2, 3, 6, 1]

    def build_initial_state(self) -> Dict[str, np.ndarray]:
        # 初始mask/预算等，参考env.py
        initial_parallel_mask = np.zeros((self.batch_size, len(self.dim_note), 2 + 1), dtype=float)
        initial_parallel_mask[:, 5:, 1:] = float('-inf')
        initial_parallel_mask[:, :, 2] = float('-inf')

        initial_order_mask = np.zeros((self.batch_size, len(self.dim_note) + 1), dtype=float)
        initial_order_mask[:, -1] = float('inf')

        tile_budgets = np.zeros((self.batch_size, len(self.dim_note), self.num_primes), dtype=np.int32)
        initial_tile_masks = np.zeros((self.batch_size, len(self.dim_note), self.num_primes, (self.max_tile + 1) * 2), dtype=float)

        for i, key in enumerate('NKCPQRS'):
            tile_budget = self.dimension_prime[key]
            for k, v in self.prime2idx.items():
                tile_budgets[:, i, v] = tile_budget[k]
                initial_tile_masks[:, i, v, tile_budget[k] + 1:] = float('-inf')

        parallel_mask = copy.deepcopy(initial_parallel_mask)
        order_mask = copy.deepcopy(initial_order_mask)
        tile_remain_budgets = copy.deepcopy(tile_budgets)
        tile_masks = copy.deepcopy(initial_tile_masks)

        length = self.num_primes * 2 + 2
        initial_trg_seq = np.zeros((self.batch_size, self.total_steps + 1, length), dtype=np.int32)
        initial_trg_seq[:, 0, 0] = self.steps_per_level
        initial_trg_seq[:, 0, 1: self.num_primes + 1] = self.max_tile
        initial_trg_seq[:, 0, self.num_primes + 1] = 2
        initial_trg_seq[:, 0, self.num_primes + 2: self.num_primes + 2 + self.num_primes] = self.max_tile

        for i in range(self.num_buf_levels):
            for j in range(self.steps_per_level):
                initial_trg_seq[:, i * self.steps_per_level + j + 1, 0] = j
                initial_trg_seq[:, i * self.steps_per_level + j + 1, self.num_primes + 1] = 0
                initial_trg_seq[:, i * self.steps_per_level + j + 1, self.num_primes + 2:] = 0
                if i == self.num_buf_levels - 1:
                    initial_trg_seq[:, i * self.steps_per_level + j + 1, 1: self.num_primes + 1] = tile_budgets[:, j]
                else:
                    initial_trg_seq[:, i * self.steps_per_level + j + 1, 1: self.num_primes + 1] = 0

        trg_seq = copy.deepcopy(initial_trg_seq[:, :1, :])
        trg_seq_disorder = copy.deepcopy(initial_trg_seq[:, 1:, :])

        # 生成一个简单的可行sol序列用于测试
        sol = np.zeros((self.total_steps, length), dtype=np.int32)
        for i in range(self.total_steps):
            sol[i, 0] = i % self.steps_per_level  # order_action
            # 使用最小的tile factors，确保乘积不超过维度
            sol[i, 1:self.num_primes + 1] = 0    # 最小化tile factors
            sol[i, self.num_primes + 1] = 0      # parallel_action
            sol[i, self.num_primes + 2:] = 0     # sp_tile_actions

        final = dict(
            trg_seq=trg_seq,
            trg_mask=np.concatenate([
                np.ones((self.batch_size, 1, length), dtype=float),
                np.zeros((self.batch_size, self.total_steps, length), dtype=float)
            ], axis=1),
            order_mask=order_mask,
            tile_remain_budgets=tile_remain_budgets,
            tile_masks=tile_masks,
            parallel_mask=parallel_mask,
            mode=self.mode,
            cur_buffer_level=self.cur_buffer_level,
            trg_seq_disorder=trg_seq_disorder,
            sol=sol,  # 添加sol序列
        )
        return final

    def get_dimension(self) -> Tuple[int, int, int, int, int, int, int]:
        return tuple(self.dimension)  # type: ignore 