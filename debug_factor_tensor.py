#!/usr/bin/env python3

import torch
from utils.factor_tensor_representation import FactorTensorRepresentation

def debug_factor_tensor():
    """调试因子张量转换过程"""
    print("=== 调试因子张量转换 ===")
    
    device = torch.device('cpu')
    factor_repr = FactorTensorRepresentation(device=device)
    
    # 问题规模
    problem_sizes = {
        'R': 3, 'S': 3, 'P': 8, 'Q': 8,
        'N': 1, 'K': 32, 'C': 16
    }
    
    # 生成随机动作
    action = torch.randn(336)
    print(f"输入动作形状: {action.shape}")
    print(f"输入动作类型: {type(action)}")
    
    try:
        # 调用action_to_factor_tensor
        result = factor_repr.action_to_factor_tensor(action, problem_sizes)
        print(f"\naction_to_factor_tensor返回:")
        print(f"  类型: {type(result)}")
        
        if isinstance(result, torch.Tensor):
            print(f"  形状: {result.shape}")
            print(f"  数据类型: {result.dtype}")
            print(f"  设备: {result.device}")
            print(f"  值范围: [{result.min():.3f}, {result.max():.3f}]")
        elif isinstance(result, dict):
            print(f"  字典键: {list(result.keys())}")
            for key, value in result.items():
                print(f"    {key}: {type(value)} - {getattr(value, 'shape', 'no shape')}")
        else:
            print(f"  内容: {result}")
            
        return result
        
    except Exception as e:
        print(f"转换失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_discretize_directly():
    """直接测试离散化方法"""
    print("\n=== 直接测试离散化 ===")
    
    device = torch.device('cpu')
    factor_repr = FactorTensorRepresentation(device=device)
    
    problem_sizes = {
        'R': 3, 'S': 3, 'P': 8, 'Q': 8,
        'N': 1, 'K': 32, 'C': 16
    }
    
    # 创建一个简单的因子张量
    factor_tensor = torch.randn(7, 6, 7)
    print(f"输入因子张量形状: {factor_tensor.shape}")
    print(f"输入因子张量类型: {type(factor_tensor)}")
    
    try:
        prime_counts = factor_repr.discretize_to_prime_counts(factor_tensor, problem_sizes)
        print(f"\ndiscretize_to_prime_counts返回:")
        print(f"  类型: {type(prime_counts)}")
        
        if isinstance(prime_counts, dict):
            print(f"  字典键: {list(prime_counts.keys())}")
            for level, level_data in prime_counts.items():
                print(f"    {level}: {type(level_data)}")
                if isinstance(level_data, dict):
                    print(f"      维度: {list(level_data.keys())}")
        
        return True
        
    except Exception as e:
        print(f"离散化失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    result1 = debug_factor_tensor()
    result2 = test_discretize_directly()
    
    print(f"\n=== 调试总结 ===")
    print(f"因子张量转换: {'✓' if result1 is not None else '✗'}")
    print(f"离散化测试: {'✓' if result2 else '✗'}")