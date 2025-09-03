#!/bin/bash
# 分布式训练启动脚本
# Distributed Training Launch Script

set -e

# 配置参数
NUM_GPUS=8  # A100 GPU数量
CONFIG_FILE="../config.py"  # 配置文件在上级目录
EXPERIMENT_NAME="qgpo_soter_8gpu_$(date +%Y%m%d_%H%M%S)"
EXPERIMENT_DIR="../experiments"  # 实验目录在上级目录
LOG_LEVEL="INFO"
SEED=42
BACKEND="nccl"

# 检查GPU可用性
echo "检查GPU可用性..."
nvidia-smi
echo ""

# 检查可用GPU数量
AVAILABLE_GPUS=$(nvidia-smi --list-gpus | wc -l)
echo "检测到 $AVAILABLE_GPUS 张GPU"

if [ $AVAILABLE_GPUS -lt $NUM_GPUS ]; then
    echo "警告: 可用GPU数量($AVAILABLE_GPUS)少于配置数量($NUM_GPUS)"
    echo "将使用所有可用GPU进行训练"
    NUM_GPUS=$AVAILABLE_GPUS
fi

echo "使用 $NUM_GPUS 张GPU进行分布式训练"
echo ""

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NCCL_DEBUG=INFO
export NCCL_TREE_THRESHOLD=0

# 创建日志目录
LOG_DIR="./logs/distributed_training_$(date +%Y%m%d_%H%M%S)"
mkdir -p $LOG_DIR

echo "日志将保存到: $LOG_DIR"
echo ""

# 启动分布式训练
echo "启动分布式训练..."
echo "命令: torchrun --nproc_per_node=$NUM_GPUS train_distributed.py --config $CONFIG_FILE --experiment-name $EXPERIMENT_NAME --experiment-dir $EXPERIMENT_DIR --log-level $LOG_LEVEL --seed $SEED --backend $BACKEND"
echo ""

# 使用torchrun启动（推荐方式）
torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29500 \
    train_distributed.py \
    --config $CONFIG_FILE \
    --experiment-name $EXPERIMENT_NAME \
    --experiment-dir $EXPERIMENT_DIR \
    --log-level $LOG_LEVEL \
    --seed $SEED \
    --backend $BACKEND \
    2>&1 | tee $LOG_DIR/training.log

# 检查训练结果
if [ $? -eq 0 ]; then
    echo ""
    echo "分布式训练成功完成！"
    echo "实验目录: $EXPERIMENT_DIR/$EXPERIMENT_NAME"
    echo "训练日志: $LOG_DIR/training.log"
else
    echo ""
    echo "分布式训练失败！"
    echo "请检查日志文件: $LOG_DIR/training.log"
    exit 1
fi

# 显示GPU使用情况
echo ""
echo "当前GPU使用情况:"
nvidia-smi