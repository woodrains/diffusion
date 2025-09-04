#!/usr/bin/env python3
"""
运行扩散模型预训练的入口脚本
使用eyeriss离线数据进行冷启动预训练
"""
import os
import sys

# 添加路径
sys.path.append('/root/GRL-tensortuing/GenerativeRL')
sys.path.append('/root/GRL-tensortuing')
sys.path.append('/root/GRL-tensortuing/experiment930')

from train.pretrain_diffusion import DiffusionPretrainer


def main():
    print("=" * 60)
    print("开始扩散模型预训练 (Eyeriss离线数据)")
    print("=" * 60)
    
    # 配置参数
    device = "cuda:4"  # 必须使用GPU4
    npz_path = "/root/GRL-tensortuing/experiment930/offline_data/soter_extracted_data.npz"
    save_dir = "/root/GRL-tensortuing/experiment930/checkpoints"
    
    # 从环境变量获取训练参数
    num_epochs = int(os.getenv('NUM_EPOCHS', '10'))
    batch_size = int(os.getenv('BATCH_SIZE', '32'))
    lr = float(os.getenv('LEARNING_RATE', '1e-4'))
    
    print(f"设备: {device}")
    print(f"数据路径: {npz_path}")
    print(f"保存目录: {save_dir}")
    print(f"训练轮数: {num_epochs}")
    print(f"批次大小: {batch_size}")
    print(f"学习率: {lr}")
    
    # 确保保存目录存在
    os.makedirs(save_dir, exist_ok=True)
    
    # 设置环境变量来传递训练参数
    os.environ['EX930_PRETRAIN_LR'] = str(lr)
    os.environ['EX930_PRETRAIN_EPOCHS'] = str(num_epochs)
    os.environ['EX930_PRETRAIN_BATCH'] = str(batch_size)
    
    # 创建预训练器
    trainer = DiffusionPretrainer(device=device)
    
    # 开始训练
    trainer.train(
        data_path=npz_path,
        save_dir=save_dir
    )
    
    print("=" * 60)
    print("预训练完成！")
    print(f"模型已保存到: {save_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
