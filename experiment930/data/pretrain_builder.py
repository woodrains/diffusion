import os
import sys
import glob
import yaml
import numpy as np
from typing import Dict, List, Tuple, Iterable

from adapters.soter_eyeriss_input import EyerissStateBuilder


def list_arch_files(in_config_dir: str) -> List[str]:
    # 以 eyeriss*.yaml 为arch候选；也可用固定 arch.yaml
    candidates = sorted(glob.glob(os.path.join(in_config_dir, 'eyeriss*.yaml')))
    if not candidates:
        # 回退到 arch.yaml
        fallback = os.path.join(in_config_dir, 'arch.yaml')
        if os.path.exists(fallback):
            candidates = [fallback]
    return candidates


def list_problem_files(tensor_comp_root: str) -> List[str]:
    problem_files = []
    for root, _, files in os.walk(tensor_comp_root):
        for f in files:
            if f.endswith('.yaml') and ('problem' in f or 'unique_layers' in f):
                problem_files.append(os.path.join(root, f))
    return sorted(problem_files)


def build_pretrain_pairs(in_config_dir: str, tensor_comp_root: str, batch_size: int = 1) -> Iterable[Tuple[Dict, Dict]]:
    arch_files = list_arch_files(in_config_dir)
    problem_files = list_problem_files(tensor_comp_root)
    for arch_yaml in arch_files:
        arch_file = os.path.splitext(os.path.basename(arch_yaml))[0]
        for problem_yaml in problem_files:
            state_builder = EyerissStateBuilder(
                in_config_dir=in_config_dir,
                arch_file=arch_file,
                use_sparse=False,
                batch_size=batch_size,
            )
            state = state_builder.build_initial_state()
            # 监督动作：后续接入Soter Transformer推理得到final_trg_seq；此处占位None
            target = {"final_trg_seq": None, "problem_path": problem_yaml, "dimension": state_builder.get_dimension()}
            yield state, target 