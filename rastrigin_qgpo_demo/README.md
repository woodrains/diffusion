# Rastrigin函数优化QGPO实验

基于GenerativeRL框架使用QGPO算法解决复杂Rastrigin函数优化问题的完整实现。

## 📋 项目概述

本项目展示了如何使用**生成式强化学习（QGPO算法）**来解决复杂的非凸优化问题。我们选择了**Rastrigin函数**作为测试案例，这是一个高度多峰的函数，具有大量局部最优点，是优化算法研究中的经典难题。

### 🎯 目标函数：Rastrigin函数
```
f(x) = A*n + Σ(xi² - A*cos(2πxi))
```
- **全局最优点**: (0, 0)
- **全局最优值**: 0
- **搜索空间**: [-5.12, 5.12]²
- **特点**: 高度多峰，具有大量局部最优点

### 🆚 实验目的
**QGPO vs PPO算法对比实验**：
- 比较生成式强化学习（QGPO）与传统强化学习（PPO）在复杂优化问题上的性能
- 分析不同算法的收敛特性、成功率和稳定性
- 验证扩散模型在连续控制优化中的优势

## 🗂️ 文件结构

```
rastrigin_qgpo_demo/
├── rastrigin_env.py                # Rastrigin函数优化环境
├── rastrigin_config.py             # QGPO算法配置文件
├── rastrigin_dataset.py            # 离线数据集生成
├── train_rastrigin_qgpo.py         # 训练脚本（高级可视化）
├── README.md                       # 本文档
└── 生成的结果文件/
    ├── qgpo_rastrigin_function_analysis.png  # 函数分析图
    └── qgpo_test_results.png                 # QGPO测试结果
```

## 🚀 快速开始

### 1. 环境要求
- Python 3.8+
- PyTorch
- GenerativeRL框架
- NumPy, Matplotlib, Seaborn

### 2. 安装依赖
```bash
# 确保已安装GenerativeRL框架
cd /root/GRL-tensortuing/GenerativeRL
```

### 3. 运行QGPO实验
```bash
cd rastrigin_qgpo_demo
python train_rastrigin_qgpo.py
```

## ⚙️ 核心组件

### 🌍 环境设计 (`rastrigin_env.py`)

- **状态空间**: 2维连续空间，表示当前参数位置
- **动作空间**: 2维连续动作，表示参数更新的方向和幅度
- **奖励函数**: 
  - 基础奖励: -f(x) （函数值的负值）
  - 改进奖励: 找到更好解时的额外奖励
  - 接近奖励: 距离全局最优点越近奖励越高

### 📊 数据集生成 (`rastrigin_dataset.py`)

多策略离线数据生成：
1. **随机策略**: 纯随机探索
2. **朝向原点策略**: 直接朝向全局最优点
3. **梯度下降策略**: 基于Rastrigin函数梯度
4. **混合策略**: 结合探索与利用

### 🧠 QGPO配置 (`rastrigin_config.py`)

生成式强化学习特有配置：
- **扩散模型**: 使用DPMSolver，17步去噪
- **引导策略**: 多层感知机，256×256隐藏层
- **价值网络**: 双Q网络架构
- **设备优化**: 使用GPU4[[memory:8051090839107238317]]

### 📊 高级可视化功能

训练脚本包含与PPO相同格式的可视化模块：

**函数分析图** (对应PPO第一幅图):
1. **3D函数景观** + Rastrigin地形
2. **2D等高线图** + 函数投影
3. **横截面分析** + 函数切片
4. **复杂性分析** + 局部最优点估计
5. **梯度场可视化** + 优化方向
6. **算法性能对比** + 预期成功率

**测试结果图** (对应PPO第二幅图):
1. **QGPO优化轨迹** + 等高线背景
2. **函数值收敛过程** + 对数尺度
3. **终点分布分析** + 密度可视化
4. **收敛距离分析** + 距离全局最优
5. **性能统计总结** + 最佳/平均/最差值
6. **成功率vs阈值** + 精度分析

## 📈 QGPO算法优势

### ✅ 技术特点
- **扩散模型生成**: 能够生成复杂的多模态策略
- **离线学习**: 无需在线探索，训练稳定
- **高维适应**: 天然适合处理高维连续动作空间
- **分布建模**: 学习整个动作分布而非点估计

### 🎯 性能预期
- **更高成功率**: 预期在复杂多峰问题上表现更好
- **更好探索**: 扩散模型天然具有随机性和多样性
- **更强泛化**: 生成模型学到的是策略分布
- **更稳定收敛**: 离线训练避免了在线探索的不稳定性

## 🔬 算法对比分析

### QGPO vs PPO
| 维度 | QGPO | PPO |
|------|------|-----|
| **学习方式** | 离线学习 | 在线学习 |
| **模型类型** | 生成式模型 | 判别式模型 |
| **策略表示** | 扩散模型 | 神经网络策略 |
| **探索机制** | 生成式采样 | 熵正则化 |
| **适用场景** | 复杂多峰优化 | 一般连续控制 |
| **训练稳定性** | 高（离线） | 中（在线波动） |

### 预期实验结果
- **QGPO优势**: 
  - 在Rastrigin函数这类多峰问题上表现更好
  - 终点分布更集中在全局最优附近
  - 成功率（函数值<1.0）更高
  
- **PPO优势**:
  - 在线学习，实时调整策略
  - 计算效率可能更高
  - 在简单凸优化问题上可能更直接

## 🛠️ 技术细节

### 扩散模型配置
```python
diffusion_model=dict(
    solver="DPMSolver",        # 去噪求解器
    steps=17,                  # 去噪步数
    path="gvp",               # 引导变分策略
    beta_0=0.1, beta_1=20.0,  # 噪声调度
)
```

### 数据集配置
```python
dataset=dict(
    num_episodes=1000,        # 离线轨迹数量
    episode_length=100,       # 每条轨迹长度
    策略类型=[随机, 朝向原点, 梯度下降, 混合]
)
```

## 📊 监控和调试

### 关键指标
- **训练损失**: 扩散模型去噪损失
- **价值网络误差**: Q函数拟合精度
- **生成质量**: 动作分布合理性
- **最终性能**: 优化成功率

### 可视化输出
- `qgpo_rastrigin_function_analysis.png`: 函数景观分析
- `qgpo_test_results.png`: QGPO测试结果对比

## 🔧 自定义配置

### 修改扩散模型参数
```python
# rastrigin_config.py中修改
diffusion_model=dict(
    steps=32,                 # 增加去噪步数
    beta_1=40.0,             # 调整噪声强度
)
```

### 调整数据集规模
```python
dataset=dict(
    num_episodes=2000,        # 增加数据量
    episode_length=150,       # 延长轨迹
)
```

## 🚀 实验扩展

### 多目标优化
- 扩展到Pareto前沿优化
- 多个Rastrigin函数同时优化
- 约束优化问题

### 更复杂函数
- Ackley函数
- Schwefel函数
- 高维Rastrigin函数
- 实际工程优化问题

### 算法改进
- 引导扩散策略
- 分层策略学习
- 元学习优化

## 📝 引用和参考

如果这个项目对你的研究有帮助，请考虑引用：

```bibtex
@misc{rastrigin_qgpo_optimization,
  title={QGPO for Complex Optimization: Rastrigin Function Case Study},
  author={GRL-tensortuing Project},
  year={2024},
  note={Diffusion-based generative reinforcement learning for optimization}
}
```

## 🎉 预期实验发现

运行本实验后，我们期望发现：

1. **📈 QGPO在多峰优化问题上的优越性**
2. **🎯 扩散模型生成策略的多样性和有效性**
3. **⚡ 离线学习在复杂优化中的稳定性优势**
4. **🔬 生成式RL与传统RL的互补性**

---

**🚀 开始你的生成式强化学习优化之旅！**

---

## 📞 联系和支持

如有问题或建议，请提交Issue或Pull Request。

**Happy Optimizing with QGPO! 🎯✨** 