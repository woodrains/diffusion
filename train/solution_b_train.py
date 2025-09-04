"""
方案B训练脚本：动态k采样 + 阶段切换训练
"""

import os
import torch
import numpy as np
from tqdm import tqdm
import sys
sys.path.append('/root/GRL-tensortuing/experiment930')

from models.solution_b_policy import create_solution_b_policy, SolutionBTrainer
from data.eyeriss_dataloader import create_eyeriss_dataloader


def train_solution_b(
    num_epochs: int = 10,
    batch_size: int = 8,
    lr: float = 1e-4,
    device: str = "cuda:4",
    save_dir: str = "/root/GRL-tensortuing/experiment930/checkpoints/solution_b"
):
    """
    方案B训练主函数
    """
    print("=" * 60)
    print("🚀 开始方案B训练：动态k采样 + 阶段切换")
    print("=" * 60)
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 创建数据加载器
    print("加载训练数据...")
    dataloader = create_eyeriss_dataloader(
        npz_path="/root/GRL-tensortuing/experiment930/offline_data/soter_extracted_data.npz",
        batch_size=batch_size
    )
    print(f"数据加载完成，共 {len(dataloader)} 个batch")
    
    # 创建策略和训练器
    print("创建方案B策略...")
    policy = create_solution_b_policy(device=device)
    trainer = SolutionBTrainer(policy, lr=lr, device=device)
    
    print(f"策略参数数量: {sum(p.numel() for p in policy.parameters()):,}")
    
    # 训练循环
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        # 阶段1训练（高维）
        phase1_losses = []
        print("阶段1训练（高维动作）...")
        
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Phase 1")):
            try:
                # 检查batch的结构
                if isinstance(batch, dict):
                    states = batch['states'].to(device)  # (B, 252)
                    actions = batch['actions'].to(device)  # (B, 336)
                else:
                    # 如果batch是tuple/list
                    states, actions = batch
                    states = states.to(device)
                    actions = actions.to(device)
                
                losses = trainer.train_step(states, actions, phase=1)
                phase1_losses.append(losses)
                
                if batch_idx >= len(dataloader) // 2:  # 只训练一半数据用于阶段1
                    break
                    
            except Exception as e:
                print(f"[警告] 阶段1 Batch {batch_idx} 失败: {e}")
                continue
        
        # 阶段2训练（低维）
        phase2_losses = []
        print("阶段2训练（低维动作）...")
        
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Phase 2")):
            try:
                # 检查batch的结构
                if isinstance(batch, dict):
                    states = batch['states'].to(device)
                    actions = batch['actions'].to(device)
                else:
                    # 如果batch是tuple/list
                    states, actions = batch
                    states = states.to(device)
                    actions = actions.to(device)
                
                losses = trainer.train_step(states, actions, phase=2)
                phase2_losses.append(losses)
                
                if batch_idx >= len(dataloader) // 2:  # 只训练一半数据用于阶段2
                    break
                    
            except Exception as e:
                print(f"[警告] 阶段2 Batch {batch_idx} 失败: {e}")
                continue
        
        # 计算平均损失
        if phase1_losses:
            avg_phase1_loss = np.mean([l['total_loss'] for l in phase1_losses])
            avg_k1 = np.mean([l['k'] for l in phase1_losses])
        else:
            avg_phase1_loss = float('inf')
            avg_k1 = 0
            
        if phase2_losses:
            avg_phase2_loss = np.mean([l['total_loss'] for l in phase2_losses])
            avg_k2 = np.mean([l['k'] for l in phase2_losses])
        else:
            avg_phase2_loss = float('inf')
            avg_k2 = 0
        
        total_avg_loss = (avg_phase1_loss + avg_phase2_loss) / 2
        
        print(f"Epoch {epoch + 1}:")
        print(f"  阶段1损失: {avg_phase1_loss:.6f} (平均k={avg_k1:.1f})")
        print(f"  阶段2损失: {avg_phase2_loss:.6f} (平均k={avg_k2:.1f})")
        print(f"  总体损失: {total_avg_loss:.6f}")
        
        # 保存最佳模型
        if total_avg_loss < best_loss:
            best_loss = total_avg_loss
            best_path = os.path.join(save_dir, "best_solution_b_policy.pth")
            torch.save({
                'policy_state_dict': policy.state_dict(),
                'optimizer_state_dict': trainer.optimizer.state_dict(),
                'epoch': epoch,
                'best_loss': best_loss,
                'config': {
                    'state_dim': policy.state_dim,
                    'action_dim': policy.action_dim,
                    'hidden_dim': policy.hidden_dim
                }
            }, best_path)
            print(f"保存最佳模型: {best_path}")
    
    print("\n" + "=" * 60)
    print(f"🎉 方案B训练完成! 最佳损失: {best_loss:.6f}")
    print(f"模型已保存到: {save_dir}")
    print("=" * 60)
    
    return policy, best_loss


def test_phase_switching():
    """
    测试阶段切换功能
    """
    print("\n测试阶段切换功能...")
    device = "cuda:4" if torch.cuda.is_available() else "cpu"
    
    policy = create_solution_b_policy(device=device)
    policy.eval()
    
    # 创建测试状态
    states = torch.randn(2, 252, device=device)
    
    with torch.no_grad():
        # 阶段1：高维输出
        print("阶段1推理（高维）:")
        output1 = policy(states, phase=1, training=False)
        print(f"  动作形状: {output1['action'].shape}")
        print(f"  有效维度数: {output1['mask'].sum(dim=-1)}")
        print(f"  非零动作数: {(output1['action'] != 0).sum(dim=-1)}")
        
        # 阶段2：低维输出
        print("阶段2推理（低维）:")
        output2 = policy(states, phase=2, training=False)
        print(f"  动作形状: {output2['action'].shape}")
        print(f"  有效维度数: {output2['mask'].sum(dim=-1)}")
        print(f"  非零动作数: {(output2['action'] != 0).sum(dim=-1)}")
        print(f"  选择的索引: {torch.argmax(output2['index_logits'], dim=-1)}")
        print(f"  增量值: {output2['delta'].squeeze()}")
    
    print("✅ 阶段切换测试完成！")


if __name__ == "__main__":
    # 从环境变量获取参数
    num_epochs = int(os.getenv('NUM_EPOCHS', 5))
    batch_size = int(os.getenv('BATCH_SIZE', 8))
    lr = float(os.getenv('LR', 1e-4))
    
    print(f"训练参数: epochs={num_epochs}, batch_size={batch_size}, lr={lr}")
    
    try:
        # 运行方案B训练
        policy, best_loss = train_solution_b(
            num_epochs=num_epochs,
            batch_size=batch_size,
            lr=lr
        )
        
        # 测试阶段切换
        test_phase_switching()
        
    except Exception as e:
        print(f"训练过程出错: {e}")
        import traceback
        traceback.print_exc()
