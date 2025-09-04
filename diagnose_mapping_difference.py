#!/usr/bin/env python3
"""
诊断我方mapping与Soter mapping的差异
找出Energy差距的根本原因
"""

import os
import sys
import torch
import numpy as np
import yaml
import tempfile

sys.path.append('/root/GRL-tensortuing/experiment930')

from train.enhanced_qgpo_trainer import EnhancedQGPOTrainer
from adapters.solution_b_timeloop_adapter import SolutionBTimeloopAdapter, SolutionBEnvironment
from adapters.soter_eyeriss_output import EnhancedEyerissOutputAdapter
from utils.soter_inspired_mapping import get_soter_inspired_mapper
from runner.timeloop_runner import CachedTimeloopRunner


def diagnose_mapping_difference():
    """诊断mapping差异的根本原因"""
    print("🔍 诊断我方mapping与Soter mapping的差异")
    print("=" * 60)
    
    device = "cuda:0"
    arch_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/eyeriss.yaml"
    
    # 测试问题
    test_dims = {'N': 1, 'K': 16, 'C': 8, 'P': 32, 'Q': 32, 'R': 3, 'S': 3}
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # 创建problem文件
        problem_config = {
            'problem': {
                'shape': 'cnn-layer',
                'instance': {
                    'R': test_dims['R'], 'S': test_dims['S'], 
                    'P': test_dims['P'], 'Q': test_dims['Q'],
                    'N': test_dims['N'], 'K': test_dims['K'], 
                    'C': test_dims['C'],
                    'Wstride': 1, 'Hstride': 1, 'Wdilation': 1, 'Hdilation': 1
                }
            }
        }
        
        problem_path = os.path.join(temp_dir, 'problem.yaml')
        with open(problem_path, 'w') as f:
            yaml.dump(problem_config, f, default_flow_style=False)
        
        # 1. 生成我方mapping（纯数学转换）
        print("\n🤖 生成我方mapping（纯数学转换）")
        print("-" * 40)
        
        # 创建一个固定的action来确保可重现性
        np.random.seed(42)
        fixed_action = np.random.randn(336) * 0.1  # 小幅扰动
        
        dimension_list = [test_dims[k] for k in ['N','K','C','P','Q','R','S']]
        
        # 使用SoterInspiredMapper进行纯数学转换
        soter_mapper = get_soter_inspired_mapper()
        our_mapping = soter_mapper.action_to_mapping(
            fixed_action, dimension_list, fixed_action[:21]
        )
        
        # 保存我方mapping
        our_mapping_path = os.path.join(temp_dir, 'our_map.yaml')
        with open(our_mapping_path, 'w') as f:
            yaml.dump(our_mapping, f, default_flow_style=False)
        
        print(f"我方mapping已保存到: {our_mapping_path}")
        
        # 2. 生成Soter baseline mapping
        print("\n📚 生成Soter baseline mapping")
        print("-" * 40)
        
        soter_adapter = EnhancedEyerissOutputAdapter(
            in_config_dir="/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config",
            arch_file="eyeriss",
            device="cuda:0"
        )
        
        # 生成Soter风格解
        soter_solution = generate_soter_solution(dimension_list)
        
        soter_result = soter_adapter.write_configs_for_solution(
            workdir=temp_dir,
            dimension=dimension_list,
            final_trg_seq=soter_solution,
            problem_override_path=problem_path
        )
        
        print(f"Soter mapping已生成")
        
        # 3. 分别用Timeloop评估两个mapping
        print("\n⚡ 分别评估两个mapping")
        print("-" * 40)
        
        # 复制必要文件并评估我方mapping
        import shutil
        our_workdir = os.path.join(temp_dir, 'our_eval')
        os.makedirs(our_workdir, exist_ok=True)
        
        shutil.copy(arch_path, os.path.join(our_workdir, 'arch.yaml'))
        shutil.copy(problem_path, os.path.join(our_workdir, 'problem.yaml'))
        shutil.copy(our_mapping_path, os.path.join(our_workdir, 'map.yaml'))
        
        # 评估我方mapping
        runner = CachedTimeloopRunner(
            workdir=our_workdir,
            timeout_seconds=30,
            force_conda_env="rtl_pilot"
        )
        
        try:
            our_metrics = runner.run()
            print(f"我方mapping结果:")
            print(f"  Utilization: {our_metrics.get('utilization', 0):.3f}")
            print(f"  Energy: {our_metrics.get('energy', 0):.1f}")
            print(f"  Cycles: {our_metrics.get('cycles', 0):.0f}")
            print(f"  EDP: {our_metrics.get('edp', 0):.1f}")
        except Exception as e:
            print(f"我方mapping评估失败: {e}")
            our_metrics = {}
        
        # 评估Soter mapping
        if soter_result['is_valid']:
            print(f"Soter mapping结果:")
            print(f"  Utilization: {soter_result['metrics'].get('utilization', 0):.3f}")
            print(f"  Energy: {soter_result['metrics'].get('energy', 0):.1f}")
            print(f"  Cycles: {soter_result['metrics'].get('cycles', 0):.0f}")
            print(f"  EDP: {soter_result['metrics'].get('edp', 0):.1f}")
        
        # 4. 对比分析mapping结构
        print("\n🔬 对比分析mapping结构")
        print("-" * 40)
        
        # 读取并对比mapping文件
        print("我方mapping结构:")
        with open(our_mapping_path, 'r') as f:
            our_map_content = yaml.safe_load(f)
        
        _analyze_mapping_structure(our_map_content, "我方")
        
        # 读取Soter mapping
        soter_mapping_path = os.path.join(temp_dir, 'map.yaml')
        if os.path.exists(soter_mapping_path):
            print("\nSoter mapping结构:")
            with open(soter_mapping_path, 'r') as f:
                soter_map_content = yaml.safe_load(f)
            _analyze_mapping_structure(soter_map_content, "Soter")
        
        # 5. 结论与建议
        if our_metrics and soter_result['is_valid']:
            energy_diff = our_metrics.get('energy', 0) - soter_result['metrics'].get('energy', 0)
            print(f"\n🎯 关键发现:")
            print(f"Energy差距: {energy_diff:+.1f} (我方 - Soter)")
            
            if energy_diff > 100:
                print(f"❌ 我方mapping的Energy效率显著低于Soter")
                print(f"🔧 建议：检查tiling策略、空间并行配置和数据流优化")
            elif energy_diff > 0:
                print(f"⚠️  我方mapping略逊于Soter")
                print(f"🔧 建议：微调tiling因子和并行策略")
            else:
                print(f"✅ 我方mapping Energy效率优于或等于Soter")


def _analyze_mapping_structure(mapping_content: dict, label: str):
    """分析mapping结构"""
    if 'mapping' not in mapping_content:
        print(f"  {label}: mapping结构异常")
        return
    
    mapping_items = mapping_content['mapping']
    
    # 按层级分组分析
    layers = {}
    for item in mapping_items:
        target = item.get('target', 'unknown')
        item_type = item.get('type', 'unknown')
        
        if target not in layers:
            layers[target] = {}
        
        if item_type == 'temporal':
            factors = item.get('factors', '')
            layers[target]['temporal'] = factors
        elif item_type == 'spatial':
            factors = item.get('factors', '')
            layers[target]['spatial'] = factors
        elif item_type == 'datatype':
            keep = item.get('keep', [])
            bypass = item.get('bypass', [])
            layers[target]['datatype'] = f"keep={keep}, bypass={bypass}"
    
    # 打印分析结果
    for layer_name in ['PsumRegFile', 'WeightRegFile', 'InputRegFile', 'DummyBuffer', 'GlobalBuffer', 'DRAM']:
        if layer_name in layers:
            print(f"  {layer_name}:")
            layer_info = layers[layer_name]
            if 'temporal' in layer_info:
                print(f"    temporal: {layer_info['temporal']}")
            if 'spatial' in layer_info:
                print(f"    spatial: {layer_info['spatial']}")


def generate_soter_solution(dimension_list) -> np.ndarray:
    """生成Soter风格解序列（固定种子确保可重现）"""
    np.random.seed(42)  # 固定种子
    N, K, C, P, Q, R, S = dimension_list
    
    solution = np.ones((42, 16), dtype=np.int32)
    
    # 设置order序列
    for level in range(6):
        start = level * 7
        solution[start:start+7, 0] = np.arange(7)
    
    # 基于Soter成功案例的保守策略
    # Level 3: DummyBuffer
    solution[21:28, 1] = min(R, 2)
    solution[21:28, 2] = min(S, 2)
    solution[21:28, 6] = min(K, 4)
    solution[21:28, 7] = min(C, 2)
    
    # Level 4: GlobalBuffer
    solution[28:35, 3] = min(P, 4)
    solution[28:35, 4] = min(Q, 4)
    
    # Level 5: DRAM
    solution[35:42, 1] = max(1, R // min(R, 2))
    solution[35:42, 2] = max(1, S // min(S, 2))
    solution[35:42, 3] = max(1, P // min(P, 4))
    solution[35:42, 4] = max(1, Q // min(Q, 4))
    solution[35:42, 5] = N
    solution[35:42, 6] = max(1, K // min(K, 4))
    solution[35:42, 7] = max(1, C // min(C, 2))
    
    return solution.reshape(1, 42, 16)


if __name__ == "__main__":
    os.environ['CUDA_VISIBLE_DEVICES'] = '4'
    diagnose_mapping_difference()
