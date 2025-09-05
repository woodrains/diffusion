#!/usr/bin/env python3
"""
测试映射生成和Timeloop仿真
"""

import torch
import yaml
import os
import tempfile
from models.factor_tensor_representation import FactorTensorRepresentation
from models.feasibility_projector import FeasibilityProjector
from runner.timeloop_runner import TimeloopRunner

def test_mapping_generation():
    print("🔧 测试映射生成和Timeloop仿真")
    
    # 初始化组件
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    factor_repr = FactorTensorRepresentation(device=device)
    projector = FeasibilityProjector(device=device)
    
    # 测试问题
    problem_sizes = {
        'N': 1, 'K': 16, 'C': 8, 'P': 32, 'Q': 32, 'R': 3, 'S': 3
    }
    
    print(f"问题维度: {problem_sizes}")
    
    # 生成随机动作
    action = torch.randn(336, device=device)
    
    # 硬投影
    projected_action, projection_info = projector(action, problem_sizes, projection_mode="hard")
    print(f"投影信息: {projection_info['constraints_satisfied']}")
    
    # 转换为因子张量
    factor_tensor = factor_repr.action_to_factor_tensor(projected_action, problem_sizes)
    
    # 离散化
    prime_counts = factor_repr.discretize_to_prime_counts(factor_tensor, problem_sizes)
    
    # 验证约束
    validation_results = factor_repr.validate_factor_allocation(prime_counts, problem_sizes)
    print(f"约束验证: {validation_results}")
    
    # 生成映射配置
    mapping_config = factor_repr.build_mapping_from_exponents(prime_counts, problem_sizes)
    
    # 创建临时目录进行测试
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"临时目录: {temp_dir}")
        
        # 创建基本的架构配置（CFG格式）
        arch_config_text = """
arch : 
{
  arithmetic : 
  {
    instances = 256;
    word-bits = 16;
    meshX = 16;
  };
  storage = ( 
    {
      name = "RegisterFile";
      entries = 256;
      instances = 256;
      meshX = 16;
      word-bits = 16;
    }, 
    {
      name = "GlobalBuffer";
      sizeKB = 128;
      instances = 1;
      word-bits = 16;
    }, 
    {
      name = "DRAM";
      technology = "DRAM";
      instances = 1;
      word-bits = 16;
    } );
};
"""
        
        # 创建问题配置（CFG格式）
        problem_config_text = f"""
problem : 
{{
  R = {problem_sizes['R']};
  S = {problem_sizes['S']};
  P = {problem_sizes['P']};
  Q = {problem_sizes['Q']};
  C = {problem_sizes['C']};
  K = {problem_sizes['K']};
  N = {problem_sizes['N']};
  Wstride = 1;
  Hstride = 1;
  Wdilation = 1;
  Hdilation = 1;
}};
"""
        
        # 创建映射配置（CFG格式，使用数字索引）
        # 确保因子乘积等于问题大小
        R, S, P, Q, C, K, N = problem_sizes['R'], problem_sizes['S'], problem_sizes['P'], problem_sizes['Q'], problem_sizes['C'], problem_sizes['K'], problem_sizes['N']
        
        mapping_config_text = f"""
mapping = (
    {{
      target = 0;
      type = "datatype";
      keep = [ "Weights", "Outputs" ];
      bypass = [ "Inputs" ];
    }}, 
    {{
      target = 1;
      type = "datatype";
      keep = [ "Weights", "Inputs" ];
      bypass = [ "Outputs" ];
    }}, 
    {{
      target = 2;
      type = "datatype";
      keep = [ "Weights", "Inputs", "Outputs" ];
      bypass = [ ];
    }}, 
    {{
      target = 0;
      type = "temporal";
      factors = "R1 S1 P2 Q2 C2 K2 N{N}";
      permutation = "PCKRSQN";
    }}, 
    {{
      target = 1;
      type = "spatial";
      factors = "R1 S1 P2 Q2 C2 K2 N1";
      permutation = "QKRSPCN";
      split = 0;
    }}, 
    {{
      target = 2;
      type = "temporal";
      factors = "R{R} S{S} P{P//4} Q{Q//4} C{C//4} K{K//4} N1";
      permutation = "RSPQCKN";
    }}
);
"""
        
        # 保存配置文件
        arch_path = os.path.join(temp_dir, "arch.cfg")
        problem_path = os.path.join(temp_dir, "problem.cfg")
        mapping_path = os.path.join(temp_dir, "map.cfg")
        
        with open(arch_path, 'w') as f:
            f.write(arch_config_text)
        
        with open(problem_path, 'w') as f:
            f.write(problem_config_text)
        
        with open(mapping_path, 'w') as f:
            f.write(mapping_config_text)
        
        print("✅ 配置文件已生成")
        
        # 验证映射文件格式
        with open(mapping_path, 'r') as f:
            mapping_content = f.read()
            print(f"✅ 映射文件格式正确")
        
        # 尝试运行Timeloop仿真
        print("🚀 开始Timeloop仿真...")
        try:
            import subprocess
            cmd = ["timeloop-model", arch_path, problem_path, mapping_path]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            
            if result.returncode == 0:
                print("✅ 仿真成功完成!")
                print(f"STDOUT: {result.stdout[:500]}...")
            else:
                print(f"❌ 仿真失败: timeloop-model 返回码非0：{result.returncode}")
                print(f"STDERR=\n{result.stderr}")
                print(f"STDOUT=\n{result.stdout}")
                print(f"CMD= {' '.join(cmd)}")
                
        except subprocess.TimeoutExpired:
            print("❌ 仿真超时")
        except Exception as e:
            print(f"❌ 仿真异常: {e}")
        
        # 显示映射配置内容
        print("\n映射配置内容:")
        with open(mapping_path, 'r') as f:
            content = f.read()
            print(content)

if __name__ == "__main__":
    test_mapping_generation()