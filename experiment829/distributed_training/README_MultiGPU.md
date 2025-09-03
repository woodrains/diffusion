# QGPO多GPU分布式训练指南

本指南介绍如何使用8张A100 GPU进行QGPO算法的分布式训练，以及如何监控训练过程。

## 🚀 快速开始

### 1. 启动分布式训练

```bash
# 进入分布式训练目录
cd distributed_training

# 方法1: 使用提供的启动脚本（推荐）
./run_distributed_training.sh

# 方法2: 手动启动
torchrun --nproc_per_node=8 train_distributed.py --config ../config.py
```

### 2. 启动训练监控

```bash
# 在另一个终端中启动监控（替换为实际的实验目录）
./start_monitor.sh ../experiments/qgpo_soter_8gpu_20240101_120000
```

## 📁 文件结构

```
experiment829/
├── distributed_training/          # 分布式训练文件夹
│   ├── train_distributed.py       # 分布式训练脚本
│   ├── run_distributed_training.sh # 分布式训练启动脚本
│   ├── monitor_training.py        # 训练监控脚本
│   ├── start_monitor.sh           # 监控启动脚本
│   └── README_MultiGPU.md         # 本文档
├── config.py                      # 配置文件（已添加分布式配置）
├── algorithms.py                  # QGPO算法实现
└── utils.py                       # 工具函数
```

## ⚙️ 配置说明

### 分布式训练配置

在 `config.py` 中已添加以下分布式训练配置：

```python
# 分布式训练配置
"distributed": True,            # 是否启用分布式训练
"world_size": 8,                # 总GPU数量
"backend": "nccl",              # 分布式后端
"find_unused_parameters": True, # DDP查找未使用参数

# 数据加载配置
"num_workers": 4,               # 数据加载器工作进程数
"pin_memory": True,             # 是否将数据固定到内存
"drop_last": True,              # 是否丢弃最后一个不完整的batch

# 验证和保存间隔
"val_interval": 10,             # 验证间隔
"save_interval": 50,            # 保存间隔
"online_data_interval": 100,    # 在线数据收集间隔
```

### GPU配置

- **GPU数量**: 8张A100
- **每GPU批大小**: 总批大小 / GPU数量
- **分布式后端**: NCCL（推荐用于GPU）
- **通信端口**: 29500（可在启动脚本中修改）

## 🔧 详细使用说明

### 分布式训练

#### 使用启动脚本（推荐）

```bash
# 启动8GPU分布式训练
./run_distributed_training.sh
```

启动脚本会自动：
- 检查GPU可用性
- 设置环境变量
- 创建日志目录
- 启动分布式训练
- 记录训练日志

#### 手动启动

```bash
# 设置环境变量
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NCCL_DEBUG=INFO

# 启动训练
torchrun --nproc_per_node=8 --master_port=29500 train_distributed.py \
    --config config.py \
    --experiment-name qgpo_soter_8gpu \
    --experiment-dir ./experiments \
    --log-level INFO \
    --seed 42
```

#### 从检查点恢复训练

```bash
# 恢复训练
torchrun --nproc_per_node=8 train_distributed.py \
    --config config.py \
    --checkpoint ./experiments/qgpo_soter_8gpu/checkpoints/best_model.pth
```

### 训练监控

#### 启动监控

```bash
# 基本监控
./start_monitor.sh ./experiments/qgpo_soter_8gpu_20240101_120000

# 自定义刷新和保存间隔
./start_monitor.sh ./experiments/qgpo_soter_8gpu_20240101_120000 15 180
```

#### 监控功能

- **实时图表**: 训练损失、验证性能、学习率变化
- **训练统计**: 进度、最佳性能、GPU使用情况
- **自动保存**: 定期保存图表和数据
- **数据导出**: CSV格式的训练数据

## 📊 监控界面说明

监控界面包含4个子图：

1. **训练损失** (左上)
   - Policy Loss: 策略网络损失
   - Critic Loss: 评价网络损失
   - BC Loss: 行为克隆损失

2. **验证性能** (右上)
   - Performance: 综合性能指标
   - Avg Return: 平均回报

3. **学习率变化** (左下)
   - 显示学习率调度过程

4. **训练统计** (右下)
   - 训练进度百分比
   - 当前损失值
   - 最佳性能
   - 估计训练时间
   - GPU使用情况

## 🗂️ 输出文件

### 训练输出

```
experiments/qgpo_soter_8gpu_YYYYMMDD_HHMMSS/
├── logs/
│   ├── training.log              # 训练日志
│   └── metrics.json              # 指标记录
├── checkpoints/
│   ├── best_model.pth            # 最佳模型
│   ├── checkpoint_epoch_100.pth  # 定期检查点
│   └── latest.pth                # 最新检查点
├── results/
│   └── training_results.json     # 训练结果
└── plots/
    ├── training_monitor_*.png     # 监控图表
    ├── training_monitor_*.pdf     # PDF格式图表
    └── training_data_*.csv        # 训练数据
```

### 监控输出

- **PNG图表**: 高分辨率训练监控图
- **PDF图表**: 矢量格式，适合论文使用
- **CSV数据**: 包含所有训练指标的数据文件

## 🔍 故障排除

### 常见问题

1. **GPU内存不足**
   ```bash
   # 减少批大小
   # 在config.py中修改batch_size
   ```

2. **分布式初始化失败**
   ```bash
   # 检查端口是否被占用
   netstat -tulpn | grep 29500
   
   # 更换端口
   torchrun --master_port=29501 ...
   ```

3. **NCCL通信错误**
   ```bash
   # 设置调试信息
   export NCCL_DEBUG=INFO
   export NCCL_DEBUG_SUBSYS=ALL
   ```

4. **监控无法找到日志**
   ```bash
   # 检查实验目录结构
   ls -la ./experiments/your_experiment/logs/
   ```

### 性能优化建议

1. **数据加载优化**
   - 增加 `num_workers`
   - 启用 `pin_memory`
   - 使用SSD存储数据

2. **网络优化**
   - 使用InfiniBand网络
   - 调整NCCL参数

3. **内存优化**
   - 启用梯度检查点
   - 使用混合精度训练

## 📈 性能预期

### 单GPU vs 8GPU

- **理论加速比**: 8x
- **实际加速比**: 6-7x（考虑通信开销）
- **内存使用**: 每GPU约12-16GB
- **训练时间**: 相比单GPU减少85%以上

### 吞吐量提升

- **单GPU**: ~100 samples/sec
- **8GPU**: ~600-700 samples/sec
- **有效批大小**: 8x原始批大小

## 🎯 最佳实践

1. **训练前检查**
   - 确认所有GPU可用
   - 检查数据路径正确
   - 验证配置文件

2. **训练过程中**
   - 定期检查监控界面
   - 观察GPU利用率
   - 监控内存使用

3. **训练后分析**
   - 分析损失曲线
   - 比较不同配置结果
   - 保存最佳模型

## 📞 技术支持

如遇到问题，请检查：
1. 日志文件中的错误信息
2. GPU状态 (`nvidia-smi`)
3. 网络连接状态
4. 磁盘空间是否充足

---

**注意**: 分布式训练需要较高的系统资源，建议在专用的训练服务器上运行。