# Timeloop-QGPO Integration

基于Timeloop的QGPO强化学习算法集成，用于硬件加速器设计空间探索和优化。

## 项目概述

本项目将Timeloop硬件建模工具与QGPO（Q-Guided Policy Optimization）强化学习算法相结合，实现了端到端的硬件加速器设计优化流程。系统能够自动探索设计空间，优化延迟、能耗和面积等多个目标。

## 主要特性

- **增强状态编码器**: 支持架构和workload的联合编码
- **多目标优化**: 同时优化延迟、能耗、面积等指标
- **SoterV4数据集支持**: 完整的数据处理和预处理流程
- **Timeloop集成**: 自动生成映射配置并调用Timeloop进行性能仿真
- **可视化和监控**: 完整的训练过程可视化和性能监控
- **模型评估**: 全面的模型性能评估和比较分析

## 目录结构

```
timeloop_qgpo_integration/
├── algorithms/              # 算法实现
│   ├── qgpo_timeloop.py    # Timeloop-QGPO算法
│   └── __init__.py
├── config/                  # 配置文件
│   ├── training_config.yaml    # 训练配置
│   ├── evaluation_config.yaml  # 评估配置
│   └── __init__.py
├── data/                    # 数据处理
│   ├── soter_v4_processor.py   # SoterV4数据处理器
│   └── __init__.py
├── encoders/                # 状态编码器
│   ├── enhanced_state_encoder.py  # 增强状态编码器
│   ├── architecture_encoder.py    # 架构编码器
│   ├── workload_encoder.py        # 工作负载编码器
│   └── __init__.py
├── environment/             # 环境定义
│   ├── qgpo_env.py         # QGPO环境
│   └── __init__.py
├── reward/                  # 奖励计算
│   ├── enhanced_timeloop_reward.py  # 增强Timeloop奖励计算器
│   └── __init__.py
├── timeloop_integration/    # Timeloop集成
│   ├── mapping_generator.py    # 映射生成器
│   ├── timeloop_runner.py      # Timeloop运行器
│   └── __init__.py
├── utils/                   # 工具模块
│   ├── enhanced_logger.py      # 增强日志记录
│   ├── visualization.py        # 可视化工具
│   ├── config_loader.py        # 配置加载器
│   ├── metrics.py              # 指标计算
│   ├── checkpoint_manager.py   # 检查点管理
│   └── __init__.py
├── train_timeloop_qgpo_main.py  # 主训练脚本
├── start_training.py            # 快速启动脚本
├── evaluate_model.py            # 模型评估脚本
└── README.md                    # 项目说明
```

## 安装和环境设置

### 1. 系统要求

- Python 3.8+
- CUDA 11.0+ (可选，用于GPU加速)
- Timeloop工具链
- 足够的存储空间用于数据集和模型

### 2. Python依赖

```bash
pip install torch torchvision torchaudio
pip install numpy pandas matplotlib seaborn
pip install pyyaml easydict tqdm
pip install wandb tensorboard
pip install scipy scikit-learn
```

### 3. Timeloop安装

请参考Timeloop官方文档安装Timeloop工具链：
```bash
# 示例安装路径
export TIMELOOP_BASE_PATH=/root/timeloop
export PATH=$TIMELOOP_BASE_PATH/build/bin:$PATH
```

### 4. 数据集准备

确保SoterV4数据集位于正确路径：
```bash
# 数据集路径示例
/root/GRL-tensortuing/experiment829/Soter_v4/
├── accelerator_1/
├── accelerator_2/
└── ...
```

## 快速开始

### 1. 使用快速启动脚本

```bash
# 基本训练
python start_training.py

# 快速测试（少量epoch）
python start_training.py --quick-test

# 调试模式
python start_training.py --debug

# 指定配置文件
python start_training.py --config config/my_config.yaml

# 从检查点恢复
python start_training.py --resume outputs/checkpoints/best_model.pth
```

### 2. 使用主训练脚本

```bash
# 完整训练
python train_timeloop_qgpo_main.py --config config/training_config.yaml

# 指定输出目录
python train_timeloop_qgpo_main.py --config config/training_config.yaml --output_dir my_experiment

# 覆盖配置参数
python train_timeloop_qgpo_main.py --config config/training_config.yaml --epochs 100 --batch_size 32
```

### 3. 模型评估

```bash
# 评估训练好的模型
python evaluate_model.py --config config/evaluation_config.yaml --checkpoint outputs/checkpoints/best_model.pth
```

## 配置说明

### 训练配置 (training_config.yaml)

主要配置项：

```yaml
experiment:
  name: "timeloop_qgpo_v1"
  description: "Timeloop-QGPO integration experiment"

dataset:
  version: "soter_v4"
  soter_v4:
    data_root: "/root/GRL-tensortuing/experiment829/Soter_v4"
    accelerator_types: ["accelerator_1", "accelerator_2"]
    workload_types: ["conv", "gemm", "dwconv"]

model:
  state_encoder:
    type: "enhanced"  # 或 "traditional"
    enhanced:
      architecture_dim: 256
      workload_dim: 256
      interaction_dim: 128

training:
  epochs: 200
  batch_size: 32
  learning_rate: 1e-4
  optimizer: "adamw"

reward:
  multi_objective:
    weights:
      latency: 0.4
      energy: 0.4
      area: 0.2
```

### 评估配置 (evaluation_config.yaml)

主要配置项：

```yaml
model:
  checkpoint_path: "outputs/checkpoints/best_model.pth"

metrics:
  performance:
    - "latency_improvement"
    - "energy_efficiency"
    - "area_efficiency"
  
  optimization:
    - "pareto_frontier"
    - "convergence_rate"

visualization:
  enabled: true
  plots:
    - "performance_comparison"
    - "pareto_frontier"
    - "training_curves"
```

## 核心组件说明

### 1. 增强状态编码器

- **ArchitectureEncoder**: 编码硬件架构信息（内存层次、计算单元、互连等）
- **WorkloadEncoder**: 编码工作负载信息（张量维度、计算模式、数据类型等）
- **EnhancedStateEncoder**: 联合编码架构和工作负载，支持交互特征学习

### 2. Timeloop集成

- **MappingGenerator**: 自动生成Timeloop映射配置
- **TimeloopRunner**: 调用Timeloop进行性能仿真
- **EnhancedTimeloopRewardCalculator**: 多目标奖励计算

### 3. QGPO算法

- **TimeloopQGPOAlgorithm**: 集成Timeloop的QGPO算法实现
- 支持连续动作空间和离散映射转换
- 多目标优化和约束处理

## 监控和可视化

### 1. 训练监控

- **Weights & Biases**: 在线训练监控和实验管理
- **TensorBoard**: 本地训练可视化
- **系统监控**: GPU/CPU使用率、内存占用等

### 2. 结果可视化

- 训练曲线（损失、奖励、学习率等）
- 性能对比图
- Pareto前沿分析
- 相关性矩阵
- 分布图和箱线图

## 输出文件说明

训练完成后，输出目录包含：

```
outputs/
├── checkpoints/             # 模型检查点
│   ├── best_model.pth      # 最佳模型
│   ├── final_model.pth     # 最终模型
│   └── epoch_*.pth         # 定期保存的检查点
├── logs/                    # 日志文件
│   ├── training.log        # 训练日志
│   ├── system_metrics.json # 系统指标
│   └── tensorboard/        # TensorBoard日志
├── metrics/                 # 指标数据
│   ├── training_metrics.json
│   └── evaluation_metrics.json
├── reports/                 # 生成的报告
│   ├── training_report.html
│   └── evaluation_report.html
├── visualizations/          # 可视化图表
│   ├── training_curves.png
│   ├── performance_comparison.png
│   └── pareto_frontier.png
└── training_summary.json    # 训练摘要
```

## 故障排除

### 常见问题

1. **CUDA内存不足**
   - 减小batch_size
   - 使用梯度累积
   - 启用混合精度训练

2. **Timeloop调用失败**
   - 检查Timeloop安装和环境变量
   - 验证映射配置文件格式
   - 查看Timeloop输出日志

3. **数据加载错误**
   - 检查数据集路径和格式
   - 验证文件权限
   - 查看数据预处理日志

4. **训练不收敛**
   - 调整学习率
   - 检查奖励函数设计
   - 增加训练数据量

### 调试技巧

```bash
# 启用调试模式
python start_training.py --debug

# 快速测试
python start_training.py --quick-test

# 检查配置
python -c "from utils.config_loader import load_config; print(load_config('config/training_config.yaml'))"
```

## 扩展和定制

### 1. 添加新的编码器

在`encoders/`目录下创建新的编码器类，继承基础编码器接口。

### 2. 自定义奖励函数

修改`reward/enhanced_timeloop_reward.py`中的奖励计算逻辑。

### 3. 添加新的数据集

在`data/`目录下实现新的数据处理器，遵循现有接口规范。

### 4. 集成其他优化算法

在`algorithms/`目录下实现新的算法，继承基础算法接口。

## 贡献指南

1. Fork项目
2. 创建特性分支
3. 提交更改
4. 推送到分支
5. 创建Pull Request

## 许可证

本项目采用MIT许可证，详见LICENSE文件。

## 联系方式

如有问题或建议，请通过以下方式联系：

- 提交Issue
- 发送邮件
- 参与讨论

## 更新日志

### v1.0.0 (当前版本)
- 初始版本发布
- 基础Timeloop-QGPO集成
- 增强状态编码器
- 多目标优化支持
- 完整的训练和评估流程

---

**注意**: 本项目仍在积极开发中，API可能会有变化。建议在生产环境使用前进行充分测试。