#!/bin/bash
# 训练监控启动脚本
# Training Monitor Launch Script

set -e

# 默认参数
REFRESH_INTERVAL=30  # 刷新间隔（秒）
SAVE_INTERVAL=300    # 保存间隔（秒）

# 检查参数
if [ $# -eq 0 ]; then
    echo "使用方法: $0 <experiment_directory> [refresh_interval] [save_interval]"
    echo "示例: $0 ../experiments/qgpo_soter_8gpu_20240101_120000 30 300"
    echo ""
    echo "参数说明:"
    echo "  experiment_directory: 实验目录路径"
    echo "  refresh_interval: 刷新间隔（秒，默认30）"
    echo "  save_interval: 保存间隔（秒，默认300）"
    exit 1
fi

EXPERIMENT_DIR=$1

# 可选参数
if [ $# -ge 2 ]; then
    REFRESH_INTERVAL=$2
fi

if [ $# -ge 3 ]; then
    SAVE_INTERVAL=$3
fi

# 检查实验目录是否存在
if [ ! -d "$EXPERIMENT_DIR" ]; then
    echo "错误: 实验目录不存在: $EXPERIMENT_DIR"
    exit 1
fi

echo "启动训练监控..."
echo "实验目录: $EXPERIMENT_DIR"
echo "刷新间隔: $REFRESH_INTERVAL 秒"
echo "保存间隔: $SAVE_INTERVAL 秒"
echo ""
echo "按 Ctrl+C 停止监控"
echo ""

# 启动监控
python monitor_training.py \
    --experiment-dir "$EXPERIMENT_DIR" \
    --refresh-interval $REFRESH_INTERVAL \
    --save-interval $SAVE_INTERVAL

echo "监控已停止"