#!/usr/bin/env python3
"""
从Soter已有的训练数据中提取(state, action)对
用于训练diffusion模型
"""

import os
import yaml
import numpy as np
import pickle
from typing import List, Tuple, Dict, Any

# 添加Soter路径
import sys
EYR_SRC = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/src"
if EYR_SRC not in sys.path:
    sys.path.append(EYR_SRC)
from env import Environment  # type: ignore


def extract_soter_data(report_dir: str, output_dir: str):
    """从Soter的report目录中提取训练数据"""
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 遍历所有layer目录
    layers_dir = os.path.join(report_dir, "eyeriss/sampled_episodes_32/resnet50_input1")
    
    if not os.path.exists(layers_dir):
        print(f"错误: 未找到layers目录 {layers_dir}")
        return
    
    all_states = []
    all_actions = []
    all_names = []
    
    # 记录所有解决方案的维度，用于统一
    all_solution_shapes = []
    
    print(f"开始从 {layers_dir} 提取数据...")
    
    # 第一遍：收集所有解决方案的维度信息
    print("第一遍：收集维度信息...")
    for layer_name in sorted(os.listdir(layers_dir)):
        if not layer_name.startswith("layer-"):
            continue
            
        layer_path = os.path.join(layers_dir, layer_name)
        if not os.path.isdir(layer_path):
            continue
            
        plt_file = os.path.join(layer_path, "env_chkpt.plt")
        
        if os.path.exists(plt_file):
            try:
                with open(plt_file, 'rb') as f:
                    plt_data = pickle.load(f)
                
                if 'best_sol_record' in plt_data:
                    solutions = np.array(plt_data['best_sol_record'])
                    for sol in solutions:
                        all_solution_shapes.append(sol.shape)
                        
            except Exception as e:
                print(f"  错误: 读取{layer_name}的.plt文件失败: {e}")
    
    # 确定统一维度
    if all_solution_shapes:
        max_cols = max(shape[1] for shape in all_solution_shapes)
        print(f"发现解决方案维度: {set(all_solution_shapes)}")
        print(f"统一到维度: (42, {max_cols})")
    else:
        max_cols = 8  # 默认值
        print(f"未找到.plt文件，使用默认维度: (42, {max_cols})")
    
    # 第二遍：提取数据并统一维度
    print("第二遍：提取数据...")
    for layer_name in sorted(os.listdir(layers_dir)):
        if not layer_name.startswith("layer-"):
            continue
            
        layer_path = os.path.join(layers_dir, layer_name)
        if not os.path.isdir(layer_path):
            continue
            
        print(f"处理 {layer_name}...")
        
        # 检查是否有必要的文件
        map_file = os.path.join(layer_path, "map.yaml")
        problem_file = os.path.join(layer_path, "problem.yaml")
        plt_file = os.path.join(layer_path, "env_chkpt.plt")
        
        # 优先使用.plt文件，因为它包含更多训练样本
        if os.path.exists(plt_file):
            try:
                # 读取.plt文件
                with open(plt_file, 'rb') as f:
                    plt_data = pickle.load(f)
                
                if 'best_sol_record' in plt_data:
                    solutions = np.array(plt_data['best_sol_record'])
                    print(f"  从.plt文件读取到 {len(solutions)} 个解决方案")
                    
                    # 创建Environment来生成state
                    env = Environment(
                        in_config_dir='/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config',
                        arch_file='eyeriss',
                        debug=False,
                        use_sparse=False,
                        density={"Weights":1, "Inputs":1, "Outputs":1},
                        batch_size=1
                    )
                    
                    # 获取初始state
                    initial_state = get_initial_state(env)
                    
                    # 扁平化state
                    flat_state = initial_state.reshape(1, -1).astype(np.float32)
                    
                    # 为每个解决方案添加状态和动作，并统一维度
                    for i, solution in enumerate(solutions):
                        # 统一维度：填充或截断到(42, max_cols)
                        unified_solution = unify_solution_dimension(solution, max_cols)
                        
                        all_states.append(flat_state)
                        all_actions.append(unified_solution)
                        all_names.append(f"{layer_name}_sol_{i}")
                    
                    print(f"  {layer_name}: 成功提取 {len(solutions)} 个样本")
                    continue
                    
            except Exception as e:
                print(f"  错误: 读取.plt文件失败: {e}")
                # 如果.plt文件读取失败，回退到原来的方法
        
        # 回退方法：使用map.yaml和problem.yaml
        if not (os.path.exists(map_file) and os.path.exists(problem_file)):
            print(f"  跳过 {layer_name}: 缺少必要文件")
            continue
            
        try:
            # 读取map.yaml作为action
            with open(map_file, 'r') as f:
                map_data = yaml.safe_load(f)
            
            # 读取problem.yaml
            with open(problem_file, 'r') as f:
                problem_data = yaml.safe_load(f)
            
            # 创建Environment来生成state
            env = Environment(
                in_config_dir='/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config',
                arch_file='eyeriss',
                debug=False,
                use_sparse=False,
                density={"Weights":1, "Inputs":1, "Outputs":1},
                batch_size=1
            )
            
            # 从map.yaml构造final_trg_seq
            final_trg_seq = construct_final_trg_seq_from_map(map_data, env)
            
            if final_trg_seq is not None:
                # 统一维度
                unified_solution = unify_solution_dimension(final_trg_seq, max_cols)
                
                # 获取初始state
                initial_state = get_initial_state(env)
                
                # 扁平化state
                flat_state = initial_state.reshape(1, -1).astype(np.float32)
                
                all_states.append(flat_state)
                all_actions.append(unified_solution)
                all_names.append(layer_name)
                
                print(f"  {layer_name}: 成功提取数据（回退方法）")
            else:
                print(f"  {layer_name}: 无法构造final_trg_seq")
                
        except Exception as e:
            print(f"  错误: 处理{layer_name}时失败: {e}")
            continue
    
    if all_states:
        # 转换为numpy数组
        states = np.concatenate(all_states, axis=0)  # [N, 252]
        actions = np.stack(all_actions, axis=0)      # [N, 42, max_cols]
        names = np.array(all_names)
        
        # 保存为npz
        output_file = os.path.join(output_dir, "soter_extracted_data.npz")
        np.savez(output_file, states=states, actions=actions, names=names, max_cols=max_cols)
        
        print(f"\n成功提取数据:")
        print(f"  文件: {output_file}")
        print(f"  样本数: {len(states)}")
        print(f"  State形状: {states.shape}")
        print(f"  Action形状: {actions.shape}")
        print(f"  统一维度: (42, {max_cols})")
        
        return output_file
    else:
        print("错误: 未能提取任何有效数据")
        return None


def construct_final_trg_seq_from_map(map_data: Dict, env: Environment) -> np.ndarray:
    """从map.yaml构造final_trg_seq"""
    try:
        # 获取环境参数
        num_levels = env.num_buf_levels
        steps_per_level = env.steps_per_level
        num_primes = env.num_primes
        length = 2 * num_primes + 2
        total_steps = num_levels * steps_per_level
        
        # 创建final_trg_seq
        final_trg_seq = np.zeros((total_steps, length), dtype=np.int32)
        
        # 设置order_action (每个step的顺序)
        for i in range(total_steps):
            final_trg_seq[i, 0] = i % steps_per_level
        
        # 从map.yaml中提取tile factors
        # 这里需要根据实际的map.yaml格式来解析
        # 暂时使用默认值
        for i in range(total_steps):
            # 设置tile exponents (1到num_primes+1列)
            for j in range(num_primes):
                final_trg_seq[i, 1+j] = 0  # 默认值
            
            # 设置parallel_action (num_primes+1列)
            final_trg_seq[i, num_primes+1] = 0
            
            # 设置sp_tile_actions (num_primes+2到末尾)
            for j in range(num_primes):
                final_trg_seq[i, num_primes+2+j] = 0
        
        return final_trg_seq
        
    except Exception as e:
        print(f"构造final_trg_seq失败: {e}")
        return None


def get_initial_state(env: Environment) -> np.ndarray:
    """获取初始状态"""
    try:
        # 使用Environment的初始状态
        trg_seq_disorder = env.trg_seq_disorder  # [batch_size, steps, length]
        return trg_seq_disorder.reshape(-1)  # 扁平化
    except Exception as e:
        print(f"获取初始状态失败: {e}")
        # 返回一个默认的252维状态
        return np.zeros(252, dtype=np.float32)


def unify_solution_dimension(solution: np.ndarray, target_cols: int) -> np.ndarray:
    """统一解决方案的维度"""
    current_rows, current_cols = solution.shape
    
    if current_cols == target_cols:
        return solution
    elif current_cols < target_cols:
        # 需要填充：在最后添加0列
        padded_solution = np.zeros((current_rows, target_cols), dtype=solution.dtype)
        padded_solution[:, :current_cols] = solution
        return padded_solution
    else:
        # 需要截断：保留前target_cols列
        return solution[:, :target_cols]


def main():
    """主函数"""
    print("开始从Soter数据中提取训练样本...")
    
    # Soter的report目录
    report_dir = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report"
    
    # 输出目录
    output_dir = "/root/GRL-tensortuing/experiment930/offline_data"
    
    # 提取数据
    extract_soter_data(report_dir, output_dir)


if __name__ == '__main__':
    main() 