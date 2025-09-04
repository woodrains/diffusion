import os
import sys
import shutil
import numpy as np
from typing import Optional, Sequence

EYR_ROOT = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/src"
if EYR_ROOT not in sys.path:
    sys.path.append(EYR_ROOT)

from timeloop_env import TimeloopEnv  # type: ignore


class EyerissOutputAdapter:
    """
    将 Soter 风格的 final_trg_seq（[steps, length] 或 [1, steps, length]）转为 Timeloop 可消费的配置：
    - 在 workdir 写出 arch.yaml / problem.yaml / map.yaml（必要时写 sparse.yaml）
    - 默认从 in_config_dir 读取 arch/mapspace/problem/sparse；如提供 problem_override，则覆盖 problem
    """

    def __init__(self, in_config_dir: str, arch_file: str = "arch", use_sparse: bool = False, density: Optional[dict] = None):
        self.in_config_dir = in_config_dir
        self.arch_file = arch_file
        self.use_sparse = use_sparse
        self.density = density if density is not None else {"Weights": 1, "Inputs": 1, "Outputs": 1}
        self._tle = TimeloopEnv(
            config_path="./tmp/ignore",
            in_config_dir=self.in_config_dir,
            arch_file=self.arch_file,
            debug=False,
            use_sparse=self.use_sparse,
            density=self.density,
        )

    def write_configs_for_solution(
        self,
        workdir: str,
        dimension: Sequence[int],
        final_trg_seq: np.ndarray,
        problem_override_path: Optional[str] = None,
    ) -> None:
        os.makedirs(workdir, exist_ok=True)
        # 规范化 final_trg_seq 形状
        if final_trg_seq.ndim == 3 and final_trg_seq.shape[0] == 1:
            sol = final_trg_seq[0]
        elif final_trg_seq.ndim == 2:
            sol = final_trg_seq
        else:
            raise ValueError(f"final_trg_seq 形状不支持: {final_trg_seq.shape}")

        # 若提供 problem_override，则优先使用其维度作为dimension_use
        override_vals = {}
        if problem_override_path is not None and os.path.exists(problem_override_path):
            import yaml
            with open(problem_override_path, "r") as f:
                override = yaml.load(f, Loader=yaml.SafeLoader)
            keys = ['N','K','C','P','Q','R','S','Wstride','Hstride','Wdilation','Hdilation']
            if isinstance(override, dict) and 'problem' in override:
                p = override['problem']
                if 'instance' in p and isinstance(p['instance'], dict):
                    for k in keys:
                        if k in p['instance']:
                            override_vals[k] = p['instance'][k]
                else:
                    for k in keys:
                        if k in p:
                            override_vals[k] = p[k]
        if all(k in override_vals for k in ['N','K','C','P','Q','R','S']):
            dimension_use = [int(override_vals['N']), int(override_vals['K']), int(override_vals['C']),
                             int(override_vals['P']), int(override_vals['Q']), int(override_vals['R']), int(override_vals['S'])]
        else:
            dimension_use = list(dimension)

        # 基于 dimension_use 计算 prime2idx
        def _pf_dict(n: int):
            d = {}
            x = int(n)
            while x % 2 == 0 and x > 0:
                d['2'] = d.get('2', 0) + 1
                x //= 2
            p = 3
            while p * p <= x:
                while x % p == 0:
                    key = f'{p}'
                    d[key] = d.get(key, 0) + 1
                    x //= p
                p += 2
            if x > 1:
                key = f'{x}'
                d[key] = d.get(key, 0) + 1
            return d
        dim_notes = ['N','K','C','P','Q','R','S']
        dimension_prime_use = {note: _pf_dict(val) for note, val in zip(dim_notes, dimension_use)}
        primes_sorted = sorted({int(p) for d in dimension_prime_use.values() for p in d.keys()})
        prime2idx = {f'{p}': i for i, p in enumerate(primes_sorted)}
        num_primes = len(prime2idx)
        required_len = num_primes * 2 + 2
        if sol.shape[1] == 16 and required_len >= 16:
            expanded = np.zeros((sol.shape[0], required_len), dtype=np.int32)
            # 选择前7个素因子（按 prime2idx 的排序）
            chosen_primes = sorted([int(p) for p in prime2idx.keys()])[:7]
            prime_to_slot = {p: i for i, p in enumerate(chosen_primes)}
            # order
            expanded[:, 0] = sol[:, 0]
            # parallel 位
            expanded[:, num_primes + 1] = sol[:, 8]
            # tiles/sp_tiles 映射
            for p, idx in prime2idx.items():
                p_int = int(p)
                if p_int in prime_to_slot:
                    s = prime_to_slot[p_int]
                    expanded[:, 1 + idx] = sol[:, 1 + s]
                    expanded[:, num_primes + 2 + idx] = sol[:, 9 + s]
            sol = expanded

        # 强制每层7步 order 覆盖 0..6，避免缺失维度导致 KeyError
        steps_per_level = 7
        total_steps = sol.shape[0]
        for b in range(0, total_steps, steps_per_level):
            e = min(b + steps_per_level, total_steps)
            sol[b:e, 0] = np.arange(0, e - b, dtype=np.int32)

        # 行数对齐：确保为 num_buffer_levels * 7 行
        num_levels = self._tle.get_num_buffer_levels()
        steps_per_level = 7
        required_rows = num_levels * steps_per_level
        if sol.shape[0] < required_rows:
            padded = np.zeros((required_rows, sol.shape[1]), dtype=np.int32)
            padded[:sol.shape[0], :] = sol
            sol = padded
            # 为每个层段设置规范的order 0..6
            for b in range(0, required_rows, steps_per_level):
                sol[b:b+steps_per_level, 0] = np.arange(0, steps_per_level, dtype=np.int32)

        # 基于TimeloopEnv生成基线arch/problem/map
        # 强制对齐维度素因子：仅在最后一层分配全部指数，其它层置1
        dim_note = ['N','K','C','P','Q','R','S']
        dimension_prime = dimension_prime_use
        num_primes = len(prime2idx.keys())
        steps_per_level = 7
        num_levels = self._tle.get_num_buffer_levels()
        for level in range(num_levels):
            start = level * steps_per_level
            end = start + steps_per_level
            # 清零当前层所有tile与sp_tile并将parallel=0
            sol[start:end, 1:1+num_primes] = 0
            sol[start:end, num_primes+1] = 0
            sol[start:end, num_primes+2:num_primes*2+2] = 0
            # 最后一层写入目标指数
            if level == num_levels - 1:
                for i in range(steps_per_level):
                    note_idx = int(sol[start + i, 0])
                    if 0 <= note_idx < len(dim_note):
                        note = dim_note[note_idx]
                        budget = dimension_prime[note]
                        for k, v in prime2idx.items():
                            sol[start + i, 1 + v] = int(budget.get(k, 0))

        arch, problem, mapping = self._tle.get_configs(dimension_use, sol)

        # 如果需要自定义 problem.yaml，则将覆盖文件中字段写入到 problem['problem']['instance']
        # 回写非维度系数（stride/dilation 等）到 problem 实例
        if override_vals:
            for k, v in override_vals.items():
                if k not in ['N','K','C','P','Q','R','S']:
                    problem['problem']['instance'][k] = int(v)

        # 将最终配置写入workdir
        self._write_yaml_files(workdir, arch, problem, mapping, write_sparse=False)

    @staticmethod
    def _write_yaml_files(workdir: str, arch: dict, problem: dict, mapping: dict, write_sparse: bool) -> None:
        import yaml

        with open(os.path.join(workdir, 'arch.yaml'), 'w') as f:
            yaml.dump(arch, f)
        with open(os.path.join(workdir, 'problem.yaml'), 'w') as f:
            yaml.dump(problem, f)
        with open(os.path.join(workdir, 'map.yaml'), 'w') as f:
            yaml.dump(mapping, f)
        if write_sparse:
            # 调用方若需要 sparse.yaml，应当已复制
            pass 