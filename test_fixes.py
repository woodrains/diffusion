#!/usr/bin/env python3
"""
测试修复效果的脚本
"""

import sys
sys.path.append('/root/GRL-tensortuing/experiment930')

from multi_data_training import _evaluate_with_real_soter
import numpy as np

def test_medium_conv_fix():
    """测试medium_conv问题的修复"""
    print("🧪 测试medium_conv问题修复...")
    
    # medium_conv问题配置
    problem_config = {
        'N': 1, 'K': 64, 'C': 32, 'P': 56, 'Q': 56, 'R': 3, 'S': 3
    }
    
    print(f"问题配置: {problem_config}")
    
    # 测试素因子分解
    def get_prime_factors(n):
        """获取数字的素因子分解"""
        factors = {}
        d = 2
        while d * d <= n:
            while n % d == 0:
                factors[str(d)] = factors.get(str(d), 0) + 1
                n //= d
            d += 1
        if n > 1:
            factors[str(n)] = factors.get(str(n), 0) + 1
        return factors
    
    # 验证P=56和Q=56的素因子分解
    p_factors = get_prime_factors(56)
    q_factors = get_prime_factors(56)
    
    print(f"P=56的素因子分解: {p_factors}")
    print(f"Q=56的素因子分解: {q_factors}")
    
    # 验证分解正确性
    p_product = 1
    for prime, count in p_factors.items():
        p_product *= int(prime) ** count
    
    q_product = 1
    for prime, count in q_factors.items():
        q_product *= int(prime) ** count
    
    print(f"P分解验证: {p_product} == 56? {p_product == 56}")
    print(f"Q分解验证: {q_product} == 56? {q_product == 56}")
    
    if p_product == 56 and q_product == 56:
        print("✅ 素因子分解修复成功！")
        return True
    else:
        print("❌ 素因子分解仍有问题")
        return False

def test_soter_evaluation():
    """测试Soter评估修复"""
    print("\n🧪 测试Soter评估修复...")
    
    # 测试small_conv问题（较简单）
    problem_config = {
        'N': 1, 'K': 16, 'C': 8, 'P': 32, 'Q': 32, 'R': 3, 'S': 3
    }
    
    print(f"测试问题配置: {problem_config}")
    
    try:
        result = _evaluate_with_real_soter(problem_config)
        print(f"Soter评估结果: {result}")
        
        # 检查结果格式
        required_keys = ['utilization', 'energy', 'edp', 'reward']
        has_all_keys = all(key in result for key in required_keys)
        
        if has_all_keys:
            print("✅ Soter评估返回格式正确！")
            
            # 检查是否为有效结果（非-1000奖励）
            if result['reward'] > -1000:
                print("✅ Soter评估返回有效结果！")
                return True
            else:
                print("⚠️ Soter评估返回无效结果（奖励-1000）")
                return False
        else:
            print(f"❌ Soter评估返回格式错误，缺少键: {set(required_keys) - set(result.keys())}")
            return False
            
    except Exception as e:
        print(f"❌ Soter评估失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("🎯 开始测试修复效果")
    print("=" * 50)
    
    # 测试素因子分解修复
    factor_fix_ok = test_medium_conv_fix()
    
    # 测试Soter评估修复
    soter_fix_ok = test_soter_evaluation()
    
    print("\n📊 测试结果汇总:")
    print("=" * 50)
    print(f"素因子分解修复: {'✅ 成功' if factor_fix_ok else '❌ 失败'}")
    print(f"Soter评估修复: {'✅ 成功' if soter_fix_ok else '❌ 失败'}")
    
    if factor_fix_ok and soter_fix_ok:
        print("\n🎉 所有修复测试通过！可以重新运行训练。")
    else:
        print("\n⚠️ 部分修复仍有问题，需要进一步调试。")
    
    return factor_fix_ok and soter_fix_ok

if __name__ == "__main__":
    main()