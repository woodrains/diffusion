#!/bin/bash

# 离线数据生成和预训练流程脚本

set -e

echo "=== 开始离线数据生成和预训练流程 ==="

# 激活环境
echo "激活rtl_pilot环境..."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate rtl_pilot

# 检查环境
if [[ "$CONDA_DEFAULT_ENV" != "rtl_pilot" ]]; then
    echo "错误: 当前环境不是rtl_pilot"
    exit 1
fi

echo "当前环境: $CONDA_DEFAULT_ENV"

# 切换到项目目录
cd /root/GRL-tensortuing/experiment930

# 创建必要的目录
mkdir -p offline_data
mkdir -p checkpoints/pretrain

echo "=== 步骤1: 生成离线数据 ==="
echo "使用Soter的Eyeriss模块生成离线数据..."

# 设置Python路径
export PYTHONPATH="/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/src:$PYTHONPATH"

# 生成离线数据
python data/offline_builder.py

if [ $? -eq 0 ]; then
    echo "离线数据生成成功!"
else
    echo "错误: 离线数据生成失败"
    exit 1
fi

echo "=== 步骤2: 开始Diffusion模型预训练 ==="
echo "使用离线数据预训练unconditional diffusion模型..."

# 预训练
python train/pretrain_diffusion.py

if [ $? -eq 0 ]; then
    echo "预训练完成!"
else
    echo "错误: 预训练失败"
    exit 1
fi

echo "=== 离线数据生成和预训练流程完成 ==="
echo "生成的离线数据: offline_data/offline_resnet50_eyeriss_soter.npz"
echo "预训练模型: checkpoints/pretrain/"
echo ""
echo "下一步: 可以开始QGPO强化学习训练" 