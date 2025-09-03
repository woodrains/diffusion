import os
import yaml
import numpy as np
from typing import List, Tuple, Dict, Any

# 直接复用Soter的Eyeriss模块进行采样
import sys
EYR_SRC = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/src"
if EYR_SRC not in sys.path:
    sys.path.append(EYR_SRC)
from env import Environment  # type: ignore
from actor import Actor  # type: ignore


def list_layers(layers_yaml: str) -> List[str]:
    """从layers.yaml读取layer名称列表"""
    with open(layers_yaml, 'r') as f:
        layers = yaml.load(f, Loader=yaml.SafeLoader)
    return layers


def sample_with_soter_actor(in_config_dir: str, arch_file: str, 
                           num_samples: int = 1) -> List[Tuple[np.ndarray, np.ndarray]]:
    """使用Soter的Actor进行采样，返回(state, action)对列表"""
    # 创建Environment（使用正确的参数）
    env = Environment(
        in_config_dir=in_config_dir,
        arch_file=arch_file,
        debug=False,
        use_sparse=False,
        density={"Weights":1, "Inputs":1, "Outputs":1},
        batch_size=1
    )
    
    # 从Environment中获取Actor所需的参数
    d_model = 512  # 默认值
    d_inner = 2048  # 默认值
    n_layers = 6  # 默认值
    n_head = 8  # 默认值
    d_k = 64  # 默认值
    d_v = 64  # 默认值
    
    # 从Environment中获取实际参数
    buf_spmap_cstr = env.buf_spmap_cstr
    buffer_size_list = env.buffer_size_list
    steps_per_level = env.steps_per_level
    problem_instance = env.dimension  # 使用dimension作为problem_instance
    prime2idx = env.prime2idx
    
    # 创建Actor（使用从Environment中获取的参数）
    actor = Actor(
        d_model=d_model,
        d_inner=d_inner,
        n_layers=n_layers,
        n_head=n_head,
        d_k=d_k,
        d_v=d_v,
        buf_spmap_cstr=buf_spmap_cstr,
        buffer_size_list=buffer_size_list,
        steps_per_level=steps_per_level,
        problem_instance=problem_instance,
        prime2idx=prime2idx
    )
    
    samples = []
    for _ in range(num_samples):
        try:
            # 获取初始状态（不重置，使用默认problem）
            state = env.get_state()
            
            # 使用Actor采样动作
            action = actor.act(state)
            
            # 提取关键信息
            trg_seq_disorder = state['trg_seq_disorder']  # [1, steps, length]
            final_trg_seq = action['final_trg_seq']       # [steps, length]
            
            # 扁平化state为R^336
            flat_state = trg_seq_disorder.reshape(1, -1).astype(np.float32)
            
            samples.append((flat_state, final_trg_seq))
            
        except Exception as e:
            print(f"    采样失败: {e}")
            continue
    
    return samples


def generate_offline_npz_with_soter(out_dir: str, dnn: str = 'resnet50', max_layers: int = 8, 
                                   samples_per_layer: int = 2):
    """使用Soter的Eyeriss模块生成离线数据"""
    os.makedirs(out_dir, exist_ok=True)
    
    eyeriss_root = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss"
    tc_root = "/root/Soter_v4/Soter_v4/Soter/TensorComputations"
    in_config_dir = os.path.join(eyeriss_root, 'in_config')
    
    # 读取layers
    layers_yaml = os.path.join(tc_root, f"{dnn}_problems/layers.yaml")
    layers = list_layers(layers_yaml)[:max_layers]
    
    all_states = []
    all_actions = []
    all_names = []
    
    print(f"开始为{dnn}的{len(layers)}层生成离线数据...")
    print("注意: 使用默认problem配置进行采样（所有layer共享相同配置）")
    
    # 为每个layer生成样本
    for i, layer in enumerate(layers):
        print(f"处理第{i+1}/{len(layers)}层: {layer}")
        
        try:
            # 使用Soter采样（不指定problem_path，使用默认配置）
            samples = sample_with_soter_actor(
                in_config_dir=in_config_dir,
                arch_file='eyeriss',
                num_samples=samples_per_layer
            )
            
            if samples:
                for j, (state, action) in enumerate(samples):
                    all_states.append(state)
                    all_actions.append(action)
                    all_names.append(f"{layer}_sample{j}")
                    
                print(f"  {layer}: 成功生成{len(samples)}个样本")
            else:
                print(f"  {layer}: 未能生成有效样本")
                
        except Exception as e:
            print(f"  错误: 处理{layer}时失败: {e}")
            continue
    
    if all_states:
        # 转换为numpy数组
        states = np.concatenate(all_states, axis=0)  # [N, 336]
        actions = np.stack(all_actions, axis=0)      # [N, steps, length]
        names = np.array(all_names)
        
        # 保存为npz
        output_file = os.path.join(out_dir, f"offline_{dnn}_eyeriss_soter.npz")
        np.savez(output_file, states=states, actions=actions, names=names)
        
        print(f"\n成功生成离线数据:")
        print(f"  文件: {output_file}")
        print(f"  样本数: {len(states)}")
        print(f"  State形状: {states.shape}")
        print(f"  Action形状: {actions.shape}")
        
        return output_file
    else:
        print("错误: 未能生成任何有效样本")
        return None


if __name__ == '__main__':
    # 生成离线数据
    generate_offline_npz_with_soter(
        out_dir="/root/GRL-tensortuing/experiment930/offline_data",
        dnn='resnet50',
        max_layers=8,
        samples_per_layer=2
    ) 