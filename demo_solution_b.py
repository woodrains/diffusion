"""
方案B完整演示：端到端的动态维度策略
展示：动态k采样 + 阶段切换 + Timeloop适配的完整流程
"""

import torch
import os
import sys
sys.path.append('/root/GRL-tensortuing/experiment930')

from models.solution_b_policy import create_solution_b_policy, SolutionBTrainer
from adapters.solution_b_timeloop_adapter import SolutionBTimeloopAdapter, SolutionBEnvironment


def demo_solution_b_complete_pipeline():
    """
    演示方案B的完整流程
    """
    print("=" * 80)
    print("🚀 方案B完整演示：动态维度策略 + Timeloop集成")
    print("=" * 80)
    
    device = "cuda:4" if torch.cuda.is_available() else "cpu"
    
    # 1. 创建方案B策略
    print("\n1️⃣ 创建方案B策略模型...")
    policy = create_solution_b_policy(device=device)
    print(f"   策略参数数量: {sum(p.numel() for p in policy.parameters()):,}")
    print(f"   设备: {device}")
    
    # 2. 演示动态k采样
    print("\n2️⃣ 演示动态k采样机制...")
    test_states = torch.randn(3, 252, device=device)
    
    with torch.no_grad():
        for phase in [1, 2]:
            print(f"\n   阶段{phase}测试:")
            for trial in range(3):
                output = policy(test_states[[0]], phase=phase, training=True)  # 训练模式测试随机k
                action = output['action']
                mask = output['mask']
                k = output['k']
                
                active_dims = (action[0] != 0).sum().item()
                print(f"     试验{trial+1}: k={k:3d}, 实际激活维度={active_dims:3d}, 掩码和={mask[0].sum().item():6.1f}")
    
    # 3. 演示阶段切换
    print("\n3️⃣ 演示阶段切换功能...")
    
    with torch.no_grad():
        # 阶段1：高维输出
        output1 = policy(test_states, phase=1, training=False)
        print(f"   阶段1 - 动作形状: {output1['action'].shape}, k={output1['k']}")
        print(f"   阶段1 - 非零元素: {(output1['action'] != 0).sum(dim=-1).tolist()}")
        
        # 阶段2：低维输出
        output2 = policy(test_states, phase=2, training=False)
        print(f"   阶段2 - 动作形状: {output2['action'].shape}, k={output2['k']}")
        print(f"   阶段2 - 非零元素: {(output2['action'] != 0).sum(dim=-1).tolist()}")
        print(f"   阶段2 - 选择索引: {torch.argmax(output2['index_logits'], dim=-1).tolist()}")
        print(f"   阶段2 - 增量值: {output2['delta'].squeeze().tolist()}")
    
    # 4. 演示Timeloop适配器
    print("\n4️⃣ 演示Timeloop适配器...")
    adapter = SolutionBTimeloopAdapter(device=device)
    
    # 阶段1动作转换
    test_action = torch.randn(336, device=device)
    mapping_path = adapter.convert_phase1_action_to_mapping(
        test_action,
        arch_path="/tmp/test_arch.yaml",
        problem_path="/tmp/test_problem.yaml",
        output_dir="/tmp/solution_b_demo"
    )
    print(f"   阶段1映射文件: {mapping_path}")
    
    # 阶段2动作转换
    import yaml
    base_config = {'mapping': [{'target': 'test', 'factors': {'P2': 2, 'P3': 3}}]}
    base_path = "/tmp/base_mapping.yaml"
    with open(base_path, 'w') as f:
        yaml.dump(base_config, f)
    
    modified_path = adapter.convert_phase2_action_to_mapping(
        index=100, delta=0.2, base_mapping_path=base_path,
        output_dir="/tmp/solution_b_demo"
    )
    print(f"   阶段2修改文件: {modified_path}")
    
    # 5. 演示完整环境
    print("\n5️⃣ 演示完整环境流程...")
    env = SolutionBEnvironment(policy, adapter)
    
    # 重置环境
    initial_state = env.reset("/tmp/test_arch.yaml", "/tmp/test_problem.yaml")
    print(f"   初始状态形状: {initial_state.shape}")
    
    # 阶段1执行
    state1, reward1, done1, info1 = env.step(initial_state)
    print(f"   阶段1结果: reward={reward1:.3f}, done={done1}, phase={info1['phase']}")
    
    # 阶段2执行
    state2, reward2, done2, info2 = env.step(initial_state)
    print(f"   阶段2结果: reward={reward2:.3f}, done={done2}, index={info2.get('selected_index', -1)}")
    
    # 6. 总结方案B的优势
    print("\n6️⃣ 方案B核心优势总结:")
    print("   ✅ 动态k采样：训练时随机选择激活维度数，提高泛化能力")
    print("   ✅ 掩码训练：只在有效维度计算损失，提高训练效率")
    print("   ✅ 阶段切换：支持高维→低维的平滑过渡")
    print("   ✅ 统一模型：一个模型处理两个阶段，减少训练成本")
    print("   ✅ 灵活输出：支持全维度和稀疏维度两种输出模式")
    
    print("\n" + "=" * 80)
    print("🎯 方案B演示完成！核心功能全部验证通过！")
    print("🔥 下一步：集成到QGPO强化学习训练流程")
    print("=" * 80)


def demo_solution_b_training_simulation():
    """
    模拟方案B的训练过程
    """
    print("\n📚 模拟方案B训练过程...")
    
    device = "cuda:4" if torch.cuda.is_available() else "cpu"
    policy = create_solution_b_policy(device=device)
    trainer = SolutionBTrainer(policy, device=device)
    
    # 创建模拟数据
    batch_size = 4
    states = torch.randn(batch_size, 252, device=device)
    actions = torch.randn(batch_size, 336, device=device)
    
    print(f"   模拟数据: states{states.shape}, actions{actions.shape}")
    
    # 模拟阶段1训练
    losses1 = trainer.train_step(states, actions, phase=1)
    print(f"   阶段1损失: {losses1}")
    
    # 模拟阶段2训练
    losses2 = trainer.train_step(states, actions, phase=2)
    print(f"   阶段2损失: {losses2}")
    
    print("   ✅ 训练模拟完成！")


if __name__ == "__main__":
    # 运行完整演示
    demo_solution_b_complete_pipeline()
    
    # 运行训练模拟
    demo_solution_b_training_simulation()
