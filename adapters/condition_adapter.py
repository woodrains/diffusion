import os
import math
import yaml
import numpy as np
from typing import Dict, Any, Tuple


def _log_norm(x: float, eps: float = 1e-6) -> float:
    return float(math.log(max(x, 0) + 1.0 + eps))


def extract_arch_features(arch_yaml: str) -> Dict[str, float]:
    with open(arch_yaml, 'r') as f:
        arch = yaml.load(f, Loader=yaml.SafeLoader)
    a = arch['architecture']
    # DRAM
    dram = a['subtree'][0]['local'][0]
    # GlobalBuffer
    gb = a['subtree'][0]['subtree'][0]['local'][0]
    # PE
    pe = a['subtree'][0]['subtree'][0]['subtree'][0]
    num_pes = int(pe['name'].split('..')[1].split(']')[0]) + 1
    # Local buffers (take first RF as representative)
    pe_rf = pe['local'][0]
    feats = {
        'gb_depth': float(gb['attributes'].get('depth', 0)),
        'gb_width': float(gb['attributes'].get('width', 0)),
        'gb_block': float(gb['attributes'].get('block-size', 1)),
        'pe_rf_depth': float(pe_rf['attributes'].get('depth', 0)),
        'pe_rf_width': float(pe_rf['attributes'].get('width', 0)),
        'pe_rf_block': float(pe_rf['attributes'].get('block-size', 1)),
        'num_pes': float(num_pes),
    }
    # log-normalize
    feats = {k: _log_norm(v) for k, v in feats.items()}
    return feats


def extract_problem_features(problem_yaml: str) -> Dict[str, float]:
    with open(problem_yaml, 'r') as f:
        p = yaml.load(f, Loader=yaml.SafeLoader)
    # 支持两种格式：problem.instance 或 顶层problem字段包含各维
    inst = p.get('problem', {}).get('instance', None)
    if inst is None:
        inst = p.get('problem', {})
    dims = {
        'N': float(inst.get('N', 1)), 'K': float(inst.get('K', 1)), 'C': float(inst.get('C', 1)),
        'P': float(inst.get('P', 1)), 'Q': float(inst.get('Q', 1)), 'R': float(inst.get('R', 1)), 'S': float(inst.get('S', 1)),
        'Wstride': float(inst.get('Wstride', 1)), 'Hstride': float(inst.get('Hstride', 1)),
        'Wdilation': float(inst.get('Wdilation', 1)), 'Hdilation': float(inst.get('Hdilation', 1)),
    }
    dims = {k: _log_norm(v) for k, v in dims.items()}
    return dims


def build_condition_vector(arch_yaml: str, problem_yaml: str) -> np.ndarray:
    arch_feats = extract_arch_features(arch_yaml)
    prob_feats = extract_problem_features(problem_yaml)
    keys_arch = ['gb_depth', 'gb_width', 'gb_block', 'pe_rf_depth', 'pe_rf_width', 'pe_rf_block', 'num_pes']
    keys_prob = ['N', 'K', 'C', 'P', 'Q', 'R', 'S', 'Wstride', 'Hstride', 'Wdilation', 'Hdilation']
    vec = [arch_feats[k] for k in keys_arch] + [prob_feats[k] for k in keys_prob]
    return np.asarray(vec, dtype=np.float32)  # 7 + 11 = 18 维


def build_condition_with_phase_t(arch_yaml: str, problem_yaml: str, phase: int = 0, t: float = 0.0) -> np.ndarray:
    base = build_condition_vector(arch_yaml, problem_yaml)
    # 追加 phase 与 t 两个标量（可选）
    return np.concatenate([base, np.asarray([float(phase), float(t)], dtype=np.float32)], axis=0)


def get_condition_dims(include_phase_t: bool = False) -> int:
    return 18 + (2 if include_phase_t else 0)


