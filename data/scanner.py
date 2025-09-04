import os
import glob
import json
import yaml
from typing import Set, Dict, Any


EYERISS_IN_CONFIG = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config"
TENSOR_COMP_ROOT = "/root/Soter_v4/Soter_v4/Soter/TensorComputations"
DATASET_ROOT = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss_4x/sampled_episodes_32"


def prime_factors(n: int) -> Set[int]:
    factors = set()
    if n is None:
        return factors
    x = int(n)
    while x % 2 == 0 and x > 0:
        factors.add(2)
        x //= 2
    p = 3
    while p * p <= x:
        while x % p == 0:
            factors.add(p)
            x //= p
        p += 2
    if x > 1:
        factors.add(x)
    return factors


def scan_num_buffer_levels(arch_yaml: str) -> int:
    with open(arch_yaml, 'r') as f:
        arch = yaml.load(f, Loader=yaml.SafeLoader)
    arch = arch['architecture']

    # 仿照 TimeloopEnv.get_buffer_info 的选择：
    # system.local[0] -> DRAM
    # chip.local[0]   -> GlobalBuffer
    # PE.local[0]     -> 第一级寄存器文件（例如 InputRegFile）
    num_buffer_levels = 0
    try:
        _ = arch['subtree'][0]['local'][0]
        num_buffer_levels += 1
        _ = arch['subtree'][0]['subtree'][0]['local'][0]
        num_buffer_levels += 1
        _ = arch['subtree'][0]['subtree'][0]['subtree'][0]['local'][0]
        num_buffer_levels += 1
    except Exception:
        # 回退：粗略统计出现的 memory-like 节点数量（保守）
        num_buffer_levels = max(1, num_buffer_levels)
    return num_buffer_levels


def scan_num_primes_max(tensor_comp_root: str) -> int:
    dims = ['N', 'K', 'C', 'P', 'Q', 'R', 'S']
    all_primes: Set[int] = set()

    # 遍历所有 *_problems/*.yaml
    for dnn_dir in glob.glob(os.path.join(tensor_comp_root, "*_problems")):
        for yml in glob.glob(os.path.join(dnn_dir, "*.yaml")):
            try:
                with open(yml, 'r') as f:
                    y = yaml.load(f, Loader=yaml.SafeLoader)
                prob = y.get('problem', {})
                # 两种格式兼容：顶层 problem 即 instance，或 problem.instance
                inst: Dict[str, Any] = prob if all(k in prob for k in dims) else prob.get('instance', {})
                for k in dims:
                    v = inst.get(k)
                    if isinstance(v, int):
                        all_primes |= prime_factors(v)
            except Exception:
                continue

    return len(sorted(all_primes))


def estimate_dataset_size(dataset_root: str) -> int:
    # 估算样本量：每层约 32 条 episode
    total_layers = 0
    for dnn in os.listdir(dataset_root):
        dnn_dir = os.path.join(dataset_root, dnn)
        if not os.path.isdir(dnn_dir):
            continue
        layer_dirs = [d for d in os.listdir(dnn_dir) if d.startswith('layer-')]
        total_layers += len(layer_dirs)
    return total_layers * 32


def main():
    arch_yaml = os.path.join(EYERISS_IN_CONFIG, 'eyeriss_4x.yaml')
    num_buffer_levels = scan_num_buffer_levels(arch_yaml)
    steps_per_level = 7
    num_primes_max = scan_num_primes_max(TENSOR_COMP_ROOT)
    action_dim = num_buffer_levels * steps_per_level * (2 * num_primes_max + 2)
    dataset_size = estimate_dataset_size(DATASET_ROOT)

    stats = {
        'arch_yaml': arch_yaml,
        'num_buffer_levels': num_buffer_levels,
        'steps_per_level': steps_per_level,
        'num_primes_max': num_primes_max,
        'action_dim': action_dim,
        'dataset_size_estimate': dataset_size,
        'dataset_root': DATASET_ROOT,
        'tensor_comp_root': TENSOR_COMP_ROOT,
    }

    out_dir = "/root/GRL-tensortuing/experiment930/tmp"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'scan_stats.json')
    with open(out_path, 'w') as f:
        json.dump(stats, f, indent=2)

    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()


