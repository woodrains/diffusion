#!/usr/bin/env python3
"""
Experiment930 主入口
QGPO for Timeloop Mapping 完整流程
"""
import os
import sys
import argparse

# 添加路径
sys.path.append('/root/GRL-tensortuing/GenerativeRL')
sys.path.append('/root/GRL-tensortuing')
sys.path.append('/root/GRL-tensortuing/experiment930')


def setup_environment():
    """设置环境变量"""
    # GPU设备
    os.environ['CUDA_VISIBLE_DEVICES'] = '4'
    
    # Timeloop路径
    os.environ['PATH'] = '/root/Soter_v4/Soter_v4/timeloop-v2.0/bin:' + os.environ.get('PATH', '')
    os.environ['LD_LIBRARY_PATH'] = '/root/Soter_v4/Soter_v4/timeloop-v2.0/lib:' + os.environ.get('LD_LIBRARY_PATH', '')
    
    print("✅ 环境设置完成")
    print(f"   GPU设备: cuda:4")
    print(f"   Timeloop路径: {os.environ['PATH'].split(':')[0]}")


def run_pretrain(args):
    """运行扩散模型预训练"""
    print("\n" + "="*60)
    print("🚀 开始扩散模型预训练")
    print("="*60)
    
    from train.run_pretrain import main as pretrain_main
    
    # 设置预训练参数
    os.environ['EX930_PRETRAIN_EPOCHS'] = str(args.pretrain_epochs)
    os.environ['EX930_PRETRAIN_BATCH'] = str(args.batch_size)
    os.environ['EX930_PRETRAIN_LR'] = str(args.pretrain_lr)
    
    pretrain_main()


def run_qgpo(args):
    """运行QGPO强化学习训练（切换到增强训练器）"""
    print("\n" + "="*60)
    print("🎯 开始QGPO强化学习训练")
    print("="*60)

    # 延迟导入以避免启动时的GPU初始化开销
    from train.enhanced_qgpo_trainer import EnhancedQGPOTrainer

    # 指定一个可靠的 arch/problem，采用 Soter Eyeriss 的 in_config
    in_config_dir = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config"
    arch_path = os.path.join(in_config_dir, "eyeriss.yaml")  # 使用具体的架构文件
    problem_path = os.path.join(in_config_dir, "problem.yaml")

    # 注意：已在 setup_environment 中设置 CUDA_VISIBLE_DEVICES=4
    # 此处应使用 cuda:0 映射到物理 GPU4
    trainer = EnhancedQGPOTrainer(device="cuda:0")
    # 这里用较小迭代进行示范，完整训练请在命令行参数中设置更大迭代
    trainer.train(arch_path=arch_path, problem_path=problem_path, num_iterations=args.qgpo_iterations)


def run_evaluation(args):
    """运行模型评估"""
    print("\n" + "="*60)
    print("📊 开始模型评估")
    print("="*60)
    
    from train.train_eyeriss_dp import main as eval_main
    
    # 设置评估参数
    os.environ['EX930_DIFF_EVAL'] = '1'
    os.environ['EX930_DNN'] = args.dnn
    os.environ['EX930_MAX_LAYERS'] = str(args.max_layers)
    os.environ['EX930_MULTI'] = str(args.eval_samples)
    
    eval_main()


def run_analysis():
    """运行素因子分析"""
    print("\n" + "="*60)
    print("🔍 开始素因子分析")
    print("="*60)
    
    from adapters.prime_subset_mapper import test_prime_subset_mapper
    test_prime_subset_mapper()


def main():
    parser = argparse.ArgumentParser(description='Experiment930: QGPO for Timeloop Mapping')
    parser.add_argument('--mode', choices=['pretrain', 'qgpo', 'eval', 'analysis', 'full'], 
                       default='full', help='运行模式')
    parser.add_argument('--dnn', default='resnet50', help='神经网络类型')
    parser.add_argument('--max_layers', type=int, default=3, help='最大层数')
    
    # 预训练参数
    parser.add_argument('--pretrain_epochs', type=int, default=5, help='预训练轮数')
    parser.add_argument('--pretrain_lr', type=float, default=1e-4, help='预训练学习率')
    parser.add_argument('--batch_size', type=int, default=16, help='批次大小')
    
    # QGPO参数
    parser.add_argument('--qgpo_iterations', type=int, default=10, help='QGPO迭代次数')
    
    # 评估参数
    parser.add_argument('--eval_samples', type=int, default=3, help='评估采样数')
    
    args = parser.parse_args()
    
    print("🎯 Experiment930: QGPO for Timeloop Mapping")
    print(f"   模式: {args.mode}")
    print(f"   网络: {args.dnn}")
    print(f"   最大层数: {args.max_layers}")
    
    # 设置环境
    setup_environment()
    
    try:
        if args.mode == 'pretrain':
            run_pretrain(args)
        elif args.mode == 'qgpo':
            run_qgpo(args)
        elif args.mode == 'eval':
            run_evaluation(args)
        elif args.mode == 'analysis':
            run_analysis()
        elif args.mode == 'full':
            # 完整流程
            print("\n🔄 运行完整QGPO流程...")
            run_analysis()
            run_pretrain(args)
            run_qgpo(args)
            run_evaluation(args)
        
        print("\n" + "="*60)
        print("🎉 实验完成！")
        print("="*60)
        
    except KeyboardInterrupt:
        print("\n⏹️ 实验被用户中断")
    except Exception as e:
        print(f"\n❌ 实验失败: {e}")
        raise


if __name__ == "__main__":
    main()
