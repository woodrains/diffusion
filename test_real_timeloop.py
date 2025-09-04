"""
测试真实Timeloop仿真集成
"""

import torch
import os
import sys
sys.path.append('/root/GRL-tensortuing/experiment930')

from models.solution_b_policy import create_solution_b_policy
from adapters.solution_b_timeloop_adapter import SolutionBTimeloopAdapter, SolutionBEnvironment


def test_real_timeloop_simulation():
    """
    测试真实Timeloop仿真
    """
    print("🔥 测试真实Timeloop仿真集成...")
    
    device = "cuda:4" if torch.cuda.is_available() else "cpu"
    
    # 创建策略和适配器
    policy = create_solution_b_policy(device=device)
    adapter = SolutionBTimeloopAdapter(device=device)
    env = SolutionBEnvironment(policy, adapter, timeloop_config_dir="/tmp/real_timeloop_test")
    
    # 使用真实的Eyeriss配置文件（eyeriss_4x与sampled_episodes_32匹配）
    arch_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/eyeriss_4x.yaml"
    problem_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss_4x/sampled_episodes_32/deepbench_input1/layer-1/problem.yaml"
    
    # 检查配置文件是否存在
    if not os.path.exists(arch_path):
        print(f"❌ 架构文件不存在: {arch_path}")
        return
    
    if not os.path.exists(problem_path):
        print(f"❌ 问题文件不存在: {problem_path}")
        return
    
    print(f"✅ 使用配置文件:")
    print(f"   架构: {arch_path}")
    print(f"   问题: {problem_path}")
    
    try:
        # 重置环境
        print("\n1️⃣ 重置环境...")
        initial_state = env.reset(arch_path, problem_path)
        print(f"   初始状态形状: {initial_state.shape}")
        
        # 测试阶段1（真实Timeloop仿真）
        print("\n2️⃣ 执行阶段1（真实Timeloop仿真）...")
        state1, reward1, done1, info1 = env.step(initial_state)
        print(f"   阶段1结果:")
        print(f"     奖励: {reward1:.6f}")
        print(f"     完成: {done1}")
        print(f"     阶段: {info1['phase']}")
        print(f"     k值: {info1['k']}")
        print(f"     映射文件: {info1['mapping_path']}")
        
        # 测试阶段2（真实Timeloop仿真）
        print("\n3️⃣ 执行阶段2（真实Timeloop仿真）...")
        state2, reward2, done2, info2 = env.step(initial_state)
        print(f"   阶段2结果:")
        print(f"     奖励: {reward2:.6f}")
        print(f"     完成: {done2}")
        print(f"     选择索引: {info2.get('selected_index', -1)}")
        print(f"     增量值: {info2.get('delta', 0.0):.6f}")
        print(f"     映射文件: {info2['mapping_path']}")
        
        # 比较两个阶段的性能
        print(f"\n4️⃣ 性能比较:")
        print(f"   阶段1奖励: {reward1:.6f}")
        print(f"   阶段2奖励: {reward2:.6f}")
        improvement = reward2 - reward1
        print(f"   改进程度: {improvement:.6f} ({'改善' if improvement > 0 else '恶化'})")
        
        print("\n✅ 真实Timeloop仿真测试完成！")
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


def test_timeloop_command_availability():
    """
    测试timeloop命令是否可用
    """
    print("🔧 检查Timeloop环境...")
    
    import subprocess
    
    try:
        # 检查timeloop-model是否可用
        result = subprocess.run(
            ["which", "timeloop-model"], 
            capture_output=True, 
            text=True,
            timeout=5
        )
        
        if result.returncode == 0:
            timeloop_path = result.stdout.strip()
            print(f"✅ timeloop-model可用: {timeloop_path}")
            
            # 测试timeloop版本（如果支持）
            try:
                version_result = subprocess.run(
                    ["timeloop-model", "--help"],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                print(f"✅ timeloop-model帮助信息可访问")
                
            except Exception as e:
                print(f"⚠️  timeloop-model版本检查失败: {e}")
                
        else:
            print("❌ timeloop-model不可用")
            print("需要设置环境变量:")
            print("export PATH=/root/Soter_v4/Soter_v4/timeloop-v2.0/bin:$PATH")
            print("export LD_LIBRARY_PATH=/root/Soter_v4/Soter_v4/timeloop-v2.0/lib:$LD_LIBRARY_PATH")
            return False
            
    except Exception as e:
        print(f"❌ 环境检查失败: {e}")
        return False
    
    return True


if __name__ == "__main__":
    print("=" * 80)
    print("🚀 真实Timeloop仿真集成测试")
    print("=" * 80)
    
    # 首先检查环境
    if test_timeloop_command_availability():
        # 然后测试真实仿真
        test_real_timeloop_simulation()
    else:
        print("❌ Timeloop环境未正确配置，跳过仿真测试")
    
    print("=" * 80)
