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

        # 基于TimeloopEnv生成基线arch/problem/map
        arch, problem, mapping = self._tle.get_configs(dimension, sol)

        # 如果需要自定义 problem.yaml，则将覆盖文件中字段写入到 problem['problem']['instance']
        if problem_override_path is not None and os.path.exists(problem_override_path):
            import yaml
            with open(problem_override_path, "r") as f:
                override = yaml.load(f, Loader=yaml.SafeLoader)
            # 兼容两种schema：
            # 1) in_config/problem.yaml 风格：problem: { instance: {...}, shape: {...} }
            # 2) TensorComputations layer 风格：problem: { N:..., K:..., ..., shape: 'cnn-layer' }
            keys = ['N', 'K', 'C', 'P', 'Q', 'R', 'S', 'Wstride', 'Hstride', 'Wdilation', 'Hdilation']
            override_vals = {}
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
            # 回写到TimeloopEnv生成的problem实例
            for k, v in override_vals.items():
                note = self._tle.get_timeloop_notation(k[0]) if k in ['N','K','C','P','Q','R','S'] else None
                if k in ['N','K','C','P','Q','R','S']:
                    problem['problem']['instance'][self._tle.get_timeloop_notation(k)] = int(v)
                else:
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