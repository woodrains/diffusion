# 传统强化学习求解二次函数优化问题

## 概述

本项目使用传统的强化学习算法（PPO）来求解二次函数优化问题，并与梯度下降方法进行对比。使用DI-engine框架实现PPO算法。

## 问题描述

**目标**: 找到二次函数 `f(x) = sum((x - target)^2)` 的最小值点

- **状态空间**: 当前参数位置 (x坐标)
- **动作空间**: 参数更新方向和步长
- **奖励函数**: 二次函数的负值（距离目标越近奖励越高）
- **目标点**: [1.0, -0.5]

## 文件结构

```
/root/GRL-tensortuing/
├── traditional_rl_env.py          # DI-engine兼容的环境实现
├── ppo_config.py                  # PPO算法配置文件
├── train_ppo_traditional.py       # PPO训练主脚本
├── test_traditional_rl.py         # 环境测试脚本
└── README_traditional_rl.md       # 说明文档
```

## 环境要求

- Python 3.7+
- PyTorch 2.0+
- DI-engine 0.5.3+
- numpy, matplotlib, easydict
- [使用GPU4][[memory:8051090839107238317]]

## 使用方法

### 1. 测试环境

首先运行测试脚本验证环境是否正常工作：

```bash
cd /root/GRL-tensortuing
python test_traditional_rl.py
```

这将：
- 测试环境基本功能
- 运行简单策略（朝目标方向移动）
- 生成对比可视化图 `test_traditional_rl_results.png`

### 2. 运行PPO训练

运行完整的PPO训练：

```bash
python train_ppo_traditional.py
```

训练过程将：
- 使用PPO算法学习最优策略
- 定期评估和保存最佳轨迹
- 生成详细的可视化结果 `ppo_traditional_results.png`
- 打印训练进度和最终结果

### 3. 查看结果

训练完成后会生成以下文件：
- `ppo_traditional_results.png`: 详细的可视化对比图
- `./log/quadratic_ppo_traditional/`: TensorBoard训练日志
- `./ckpt/quadratic_ppo_traditional/`: 模型检查点

## 可视化内容

生成的可视化图包含四个子图：

1. **PPO轨迹图**: 显示PPO算法学习到的多条优化轨迹
2. **PPO vs 梯度下降对比**: 直接对比两种方法的轨迹
3. **收敛性分析**: 比较两种方法的收敛速度
4. **训练过程**: 显示PPO训练过程中的奖励变化/性能对比

## 配置说明

### 环境配置 (ppo_config.py)

```python
# 环境参数
dim=2,                    # 参数空间维度
target=[1.0, -0.5],      # 目标最优点
max_steps=50,            # 最大步数
action_bounds=[-2.0, 2.0], # 动作边界
state_bounds=[-5.0, 5.0],  # 状态边界
learning_rate=0.1,        # 环境学习率
```

### PPO算法配置

```python
# PPO核心参数
batch_size=64,           # 批大小
learning_rate=3e-4,      # 学习率
clip_ratio=0.2,          # PPO裁剪参数
entropy_weight=0.01,     # 熵正则化权重
epoch_per_collect=10,    # 每次收集后训练轮数
```

## 算法特点

### PPO算法优势
- **稳定性**: 使用重要性采样和裁剪机制，训练稳定
- **样本效率**: 可以重复使用收集的经验数据
- **探索能力**: 具有随机性，能够探索不同的路径
- **鲁棒性**: 对超参数不敏感

### 与梯度下降对比
- **梯度下降**: 确定性，直接朝最优方向移动，收敛快
- **PPO**: 随机性，需要学习过程，但具有更好的探索能力

## 实验结果

典型的实验结果显示：
- PPO能够成功学习到接近最优的策略
- 虽然PPO收敛速度比梯度下降慢，但展现了强化学习的探索特性
- PPO生成的轨迹更加多样化，体现了策略的随机性

## 故障排除

### 常见问题

1. **CUDA设备问题**: 确保GPU4可用，或修改配置使用CPU
2. **内存不足**: 减少batch_size或collector_env_num
3. **训练不收敛**: 调整学习率或增加训练迭代数

### 调试建议

1. 先运行测试脚本确认环境正常
2. 检查GPU内存使用情况
3. 查看TensorBoard日志了解训练进度
4. 如果训练时间过长，可以减少最大迭代数

## 扩展实验

可以尝试的扩展：
1. 修改目标点位置测试不同场景
2. 调整环境参数（维度、边界等）
3. 尝试其他RL算法（如DDPG、SAC等）
4. 添加更复杂的奖励函数

## 参考

- [DI-engine Documentation](https://di-engine-docs.readthedocs.io/)
- [PPO Paper](https://arxiv.org/abs/1707.06347)
- [强化学习优化理论](https://www.example.com) 