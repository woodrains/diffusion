#!/usr/bin/env python3
"""
测试和验证完整的PMDP-QGPO算法性能

测试内容：
1. PMDP投影器的约束满足能力
2. 可行性损失的收敛性
3. QGPO与PMDP的集成效果
4. 整体算法的映射质量和效率
"""

import torch
import numpy as np
import os
import sys
import time
import json
from typing import Dict, List, Tuple, Any
import matplotlib.pyplot as plt
from collections import defaultdict

# 添加项目路径
sys.path.append('/root/GRL-tensortuing/experiment930')

from train.enhanced_qgpo_trainer import EnhancedQGPOTrainer
from models.conditional_diffusion_policy import ConditionalDiffusionPolicy
from adapters.solution_b_timeloop_adapter import SolutionBEnvironment, SolutionBTimeloopAdapter
from utils.factor_tensor_representation import FactorTensorRepresentation, FeasibilityProjector
from utils.optimized_training_flow import OptimizedTrainingFlow

class PMDPQGPOTester:
    """
    PMDP-QGPO算法的综合测试器
    """
    
    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self.test_results = {}
        
        # 测试配置
        self.test_configs = {
            'small': {'N': 1, 'K': 32, 'C': 16, 'P': 28, 'Q': 28, 'R': 3, 'S': 3},
            'medium': {'N': 1, 'K': 64, 'C': 32, 'P': 56, 'Q': 56, 'R': 3, 'S': 3},
            'large': {'N': 1, 'K': 128, 'C': 64, 'P': 112, 'Q': 112, 'R': 5, 'S': 5}
        }
        
        # 创建测试目录
        self.test_dir = "/tmp/pmdp_qgpo_test"
        os.makedirs(self.test_dir, exist_ok=True)
        
    def test_pmdp_projector(self) -> Dict[str, Any]:
        """
        测试PMDP投影器的约束满足能力
        """
        print("\n🧪 测试PMDP投影器...")
        
        results = {}
        
        for config_name, problem_sizes in self.test_configs.items():
            print(f"\n测试配置: {config_name} - {problem_sizes}")
            
            # 创建投影器
            factor_repr = FactorTensorRepresentation()
            projector = FeasibilityProjector(factor_repr)
            
            # 生成随机动作
            num_test_actions = 100
            test_actions = torch.randn(num_test_actions, 336, device=self.device)
            
            constraint_violations_before = []
            constraint_violations_after = []
            projection_times = []
            
            for i in range(num_test_actions):
                action = test_actions[i]
                
                # 投影前的约束违反
                violations_before = self._count_constraint_violations(
                    action, problem_sizes, factor_repr, projector
                )
                constraint_violations_before.append(violations_before)
                
                # 执行投影
                start_time = time.time()
                projected_action = projector(
                    action, problem_sizes, hard_projection=True
                )
                projection_time = time.time() - start_time
                projection_times.append(projection_time)
                
                # 投影后的约束违反
                violations_after = self._count_constraint_violations(
                    projected_action, problem_sizes, factor_repr, projector
                )
                constraint_violations_after.append(violations_after)
            
            # 计算统计信息
            config_results = {
                'avg_violations_before': np.mean(constraint_violations_before),
                'avg_violations_after': np.mean(constraint_violations_after),
                'violation_reduction_rate': 1 - np.mean(constraint_violations_after) / max(np.mean(constraint_violations_before), 1),
                'avg_projection_time': np.mean(projection_times),
                'feasible_rate_after': np.mean([v == 0 for v in constraint_violations_after]),
                'max_violations_after': np.max(constraint_violations_after)
            }
            
            results[config_name] = config_results
            
            print(f"  约束违反 (投影前): {config_results['avg_violations_before']:.1f}")
            print(f"  约束违反 (投影后): {config_results['avg_violations_after']:.1f}")
            print(f"  违反减少率: {config_results['violation_reduction_rate']:.1%}")
            print(f"  可行率: {config_results['feasible_rate_after']:.1%}")
            print(f"  平均投影时间: {config_results['avg_projection_time']*1000:.1f}ms")
        
        self.test_results['pmdp_projector'] = results
        return results
    
    def test_feasibility_loss_convergence(self) -> Dict[str, Any]:
        """
        测试可行性损失的收敛性
        """
        print("\n📈 测试可行性损失收敛性...")
        
        # 创建简化的策略网络
        policy = ConditionalDiffusionPolicy(
            state_dim=252,
            action_dim=336,
            hidden_dim=256,
            num_diffusion_steps=10,  # 减少时间步以加快测试
            device=self.device,
            enable_pmdp=True,
            projection_temperature=1.0
        )
        
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
        
        # 生成训练数据
        num_samples = 200
        states = torch.randn(num_samples, 252, device=self.device)
        target_actions = torch.randn(num_samples, 336, device=self.device)
        problem_sizes = self.test_configs['medium']
        
        # 训练循环
        num_epochs = 50
        loss_history = {
            'total_loss': [],
            'denoising_loss': [],
            'feasibility_loss': []
        }
        
        for epoch in range(num_epochs):
            epoch_losses = {'total': [], 'denoising': [], 'feasibility': []}
            
            for i in range(0, num_samples, 16):  # 批量大小16
                batch_states = states[i:i+16]
                batch_actions = target_actions[i:i+16]
                
                optimizer.zero_grad()
                
                # 前向传播
                output = policy(batch_states, training=True, problem_sizes=problem_sizes)
                
                # 计算去噪损失（简化版）
                denoising_loss = torch.nn.functional.mse_loss(
                    output['action'], batch_actions
                )
                
                # 计算可行性损失
                feasibility_loss = policy.compute_feasibility_loss(
                    output['action'], problem_sizes
                )
                
                # 总损失
                total_loss = denoising_loss + 0.5 * feasibility_loss
                
                total_loss.backward()
                optimizer.step()
                
                # 记录损失
                epoch_losses['total'].append(total_loss.item())
                epoch_losses['denoising'].append(denoising_loss.item())
                epoch_losses['feasibility'].append(feasibility_loss if isinstance(feasibility_loss, float) else feasibility_loss.item())
            
            # 记录平均损失
            for key in loss_history:
                loss_key = key.split('_')[0]  # 'total_loss' -> 'total'
                loss_history[key].append(np.mean(epoch_losses[loss_key]))
            
            if epoch % 10 == 0:
                print(f"  Epoch {epoch}: Total={loss_history['total_loss'][-1]:.4f}, "
                      f"Denoising={loss_history['denoising_loss'][-1]:.4f}, "
                      f"Feasibility={loss_history['feasibility_loss'][-1]:.4f}")
        
        # 分析收敛性
        convergence_results = {
            'final_total_loss': loss_history['total_loss'][-1],
            'final_feasibility_loss': loss_history['feasibility_loss'][-1],
            'feasibility_loss_reduction': 1 - loss_history['feasibility_loss'][-1] / loss_history['feasibility_loss'][0],
            'convergence_rate': self._calculate_convergence_rate(loss_history['feasibility_loss']),
            'loss_history': loss_history
        }
        
        print(f"  最终可行性损失: {convergence_results['final_feasibility_loss']:.4f}")
        print(f"  可行性损失减少: {convergence_results['feasibility_loss_reduction']:.1%}")
        print(f"  收敛率: {convergence_results['convergence_rate']:.3f}")
        
        self.test_results['feasibility_convergence'] = convergence_results
        return convergence_results
    
    def test_qgpo_pmdp_integration(self) -> Dict[str, Any]:
        """
        测试QGPO与PMDP的集成效果
        """
        print("\n🔗 测试QGPO-PMDP集成...")
        
        # 创建测试用的arch和problem文件
        arch_path, problem_path = self._create_test_configs()
        
        try:
            # 创建QGPO训练器（启用PMDP）
            trainer_pmdp = EnhancedQGPOTrainer(
                state_dim=252,
                action_dim=336,
                hidden_dim=256,
                device=self.device,
                enable_pmdp=True,
                projection_temperature=1.0,
                feasibility_loss_weight=1.0
            )
            
            # 创建QGPO训练器（不启用PMDP）
            trainer_baseline = EnhancedQGPOTrainer(
                state_dim=252,
                action_dim=336,
                hidden_dim=256,
                device=self.device,
                enable_pmdp=False
            )
            
            # 创建优化训练流程
            optimized_flow = OptimizedTrainingFlow(
                trainer_pmdp,
                enable_prefiltering=True,
                batch_timeloop_calls=True,
                cache_mappings=True
            )
            
            # 短期训练测试
            num_iterations = 20
            problem_sizes = self.test_configs['medium']
            
            # 测试PMDP版本
            print("  训练PMDP-QGPO...")
            pmdp_results = self._run_short_training(
                trainer_pmdp, arch_path, problem_path, 
                num_iterations, problem_sizes, optimized_flow
            )
            
            # 测试基线版本
            print("  训练基线QGPO...")
            baseline_results = self._run_short_training(
                trainer_baseline, arch_path, problem_path,
                num_iterations, problem_sizes
            )
            
            # 比较结果
            integration_results = {
                'pmdp_constraint_accuracy': pmdp_results['final_constraint_accuracy'],
                'baseline_constraint_accuracy': baseline_results['final_constraint_accuracy'],
                'pmdp_avg_reward': pmdp_results['final_avg_reward'],
                'baseline_avg_reward': baseline_results['final_avg_reward'],
                'constraint_improvement': pmdp_results['final_constraint_accuracy'] - baseline_results['final_constraint_accuracy'],
                'reward_improvement': pmdp_results['final_avg_reward'] - baseline_results['final_avg_reward'],
                'pmdp_training_time': pmdp_results['training_time'],
                'baseline_training_time': baseline_results['training_time'],
                'optimization_stats': optimized_flow.get_optimization_stats()
            }
            
            print(f"  PMDP约束准确性: {integration_results['pmdp_constraint_accuracy']:.3f}")
            print(f"  基线约束准确性: {integration_results['baseline_constraint_accuracy']:.3f}")
            print(f"  约束改进: {integration_results['constraint_improvement']:.3f}")
            print(f"  奖励改进: {integration_results['reward_improvement']:.3f}")
            
            self.test_results['qgpo_pmdp_integration'] = integration_results
            return integration_results
            
        except Exception as e:
            print(f"  ❌ 集成测试失败: {e}")
            return {'error': str(e)}
    
    def test_overall_performance(self) -> Dict[str, Any]:
        """
        测试整体算法的映射质量和效率
        """
        print("\n🎯 测试整体性能...")
        
        performance_results = {}
        
        for config_name, problem_sizes in self.test_configs.items():
            print(f"\n测试配置: {config_name}")
            
            # 创建策略
            policy = ConditionalDiffusionPolicy(
                state_dim=252,
                action_dim=336,
                hidden_dim=256,
                num_diffusion_steps=20,
                device=self.device,
                enable_pmdp=True,
                projection_temperature=0.5  # 更严格的投影
            )
            
            # 生成测试状态
            num_test_states = 50
            test_states = torch.randn(num_test_states, 252, device=self.device)
            
            # 性能指标
            generation_times = []
            constraint_satisfaction_rates = []
            action_qualities = []
            
            for i in range(num_test_states):
                state = test_states[i:i+1]
                
                # 生成动作
                start_time = time.time()
                with torch.no_grad():
                    output = policy(
                        state, 
                        training=False, 
                        cfg_guidance=True,
                        problem_sizes=problem_sizes
                    )
                    action = output['action'].squeeze(0)
                generation_time = time.time() - start_time
                generation_times.append(generation_time)
                
                # 检查约束满足
                violations = self._count_constraint_violations(
                    action, problem_sizes, 
                    policy.factor_repr, policy.feasibility_projector
                )
                constraint_satisfaction_rates.append(violations == 0)
                
                # 评估动作质量（简化版）
                quality_score = self._evaluate_action_quality(action, problem_sizes)
                action_qualities.append(quality_score)
            
            # 计算配置结果
            config_performance = {
                'avg_generation_time': np.mean(generation_times),
                'constraint_satisfaction_rate': np.mean(constraint_satisfaction_rates),
                'avg_action_quality': np.mean(action_qualities),
                'generation_throughput': 1.0 / np.mean(generation_times),  # actions/second
                'std_generation_time': np.std(generation_times),
                'std_action_quality': np.std(action_qualities)
            }
            
            performance_results[config_name] = config_performance
            
            print(f"  生成时间: {config_performance['avg_generation_time']*1000:.1f}ms")
            print(f"  约束满足率: {config_performance['constraint_satisfaction_rate']:.1%}")
            print(f"  平均动作质量: {config_performance['avg_action_quality']:.3f}")
            print(f"  生成吞吐量: {config_performance['generation_throughput']:.1f} actions/s")
        
        self.test_results['overall_performance'] = performance_results
        return performance_results
    
    def _count_constraint_violations(self, action: torch.Tensor, problem_sizes: Dict[str, int],
                                   factor_repr: FactorTensorRepresentation, 
                                   projector: FeasibilityProjector) -> int:
        """
        计算约束违反数量
        """
        try:
            components = factor_repr.action_to_factor_tensor(action, apply_softmax=False)
            factor_tensor = components['factor_tensor']
            violations = projector._check_constraint_violations(
                factor_tensor, problem_sizes
            )
            total_violations = 0
            for constraint_type, violation_list in violations.items():
                total_violations += len(violation_list)
            return total_violations
        except Exception as e:
            print(f"约束检查错误: {e}")
            return 999  # 出错时认为有大量违反
    
    def _calculate_convergence_rate(self, loss_sequence: List[float]) -> float:
        """
        计算损失序列的收敛率
        """
        if len(loss_sequence) < 10:
            return 0.0
        
        # 计算后半段的平均斜率
        mid_point = len(loss_sequence) // 2
        recent_losses = loss_sequence[mid_point:]
        
        if len(recent_losses) < 2:
            return 0.0
        
        # 线性拟合
        x = np.arange(len(recent_losses))
        slope = np.polyfit(x, recent_losses, 1)[0]
        
        # 返回负斜率（下降越快，收敛率越高）
        return max(0, -slope)
    
    def _create_test_configs(self) -> Tuple[str, str]:
        """
        创建测试用的arch和problem配置文件
        """
        # 简化的arch配置
        arch_config = {
            'architecture': {
                'version': '0.3',
                'subtree': [
                    {
                        'name': 'system',
                        'attributes': {'technology': 45},
                        'local': [
                            {
                                'name': 'DRAM',
                                'class': 'DRAM',
                                'attributes': {
                                    'type': 'LPDDR4',
                                    'width': 64,
                                    'block-size': 8
                                }
                            }
                        ],
                        'subtree': [
                            {
                                'name': 'chip',
                                'local': [
                                    {
                                        'name': 'GlobalBuffer',
                                        'class': 'smartbuffer_SRAM',
                                        'attributes': {
                                            'memory_depth': 16384,
                                            'memory_width': 64,
                                            'n_banks': 32
                                        }
                                    }
                                ],
                                'subtree': [
                                    {
                                        'name': 'PE[0..15]',
                                        'local': [
                                            {
                                                'name': 'PEWeightBuffer',
                                                'class': 'smartbuffer_RF',
                                                'attributes': {
                                                    'memory_depth': 512,
                                                    'memory_width': 16
                                                }
                                            },
                                            {
                                                'name': 'PEAccuBuffer', 
                                                'class': 'smartbuffer_RF',
                                                'attributes': {
                                                    'memory_depth': 128,
                                                    'memory_width': 24
                                                }
                                            },
                                            {
                                                'name': 'PEInputBuffer',
                                                'class': 'smartbuffer_RF', 
                                                'attributes': {
                                                    'memory_depth': 256,
                                                    'memory_width': 16
                                                }
                                            },
                                            {
                                                'name': 'MAC',
                                                'class': 'intmac',
                                                'attributes': {
                                                    'multiplier_width': 16,
                                                    'adder_width': 24
                                                }
                                            }
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                ]
            }
        }
        
        # 简化的problem配置
        problem_config = {
            'problem': {
                'shape': {
                    'name': 'CNN-Layer',
                    'dimensions': ['N', 'K', 'C', 'R', 'S', 'P', 'Q'],
                    'data-spaces': [
                        {
                            'name': 'Weights',
                            'projection': [
                                [['K']],
                                [['C']],
                                [['R']],
                                [['S']]
                            ]
                        },
                        {
                            'name': 'Inputs',
                            'projection': [
                                [['N']],
                                [['C']],
                                [['R', 'P']],
                                [['S', 'Q']]
                            ]
                        },
                        {
                            'name': 'Outputs',
                            'projection': [
                                [['N']],
                                [['K']],
                                [['P']],
                                [['Q']]
                            ]
                        }
                    ]
                },
                'instance': {
                    'N': 1, 'K': 64, 'C': 32, 'P': 56, 'Q': 56, 'R': 3, 'S': 3
                }
            }
        }
        
        # 保存配置文件
        arch_path = os.path.join(self.test_dir, "test_arch.yaml")
        problem_path = os.path.join(self.test_dir, "test_problem.yaml")
        
        import yaml
        with open(arch_path, 'w') as f:
            yaml.dump(arch_config, f)
        with open(problem_path, 'w') as f:
            yaml.dump(problem_config, f)
        
        return arch_path, problem_path
    
    def _run_short_training(self, trainer, arch_path: str, problem_path: str,
                          num_iterations: int, problem_sizes: Dict[str, int],
                          optimized_flow=None) -> Dict[str, Any]:
        """
        运行短期训练测试
        """
        start_time = time.time()
        
        constraint_accuracies = []
        avg_rewards = []
        
        for iteration in range(num_iterations):
            # 收集经验
            if optimized_flow:
                collect_stats = optimized_flow.optimized_collect_experience(
                    arch_path, problem_path, num_episodes=2, problem_sizes=problem_sizes
                )
            else:
                collect_stats = trainer.collect_experience(
                    arch_path, problem_path, num_episodes=2, problem_sizes=problem_sizes
                )
            
            constraint_accuracies.append(collect_stats['constraint_accuracy'])
            avg_rewards.append(collect_stats['avg_reward'])
            
            # 训练步骤
            if optimized_flow:
                train_stats = optimized_flow.progressive_train_step(iteration)
            else:
                train_stats = trainer.train_step()
            
            if 'skipped' in train_stats:
                continue
        
        training_time = time.time() - start_time
        
        return {
            'final_constraint_accuracy': np.mean(constraint_accuracies[-5:]) if constraint_accuracies else 0.0,
            'final_avg_reward': np.mean(avg_rewards[-5:]) if avg_rewards else 0.0,
            'training_time': training_time,
            'constraint_accuracy_trend': constraint_accuracies,
            'avg_reward_trend': avg_rewards
        }
    
    def _count_constraint_violations(self, action: torch.Tensor, problem_sizes: Dict[str, int], 
                                   factor_repr: FactorTensorRepresentation, 
                                   projector: FeasibilityProjector) -> int:
        """
        计算约束违反数量
        """
        try:
            # 转换为因子张量
            factor_tensor = factor_repr.action_to_factor_tensor(action, problem_sizes)
            
            # 离散化
            prime_counts = factor_repr.discretize_to_prime_counts(factor_tensor, problem_sizes)
            
            # 验证约束
            validation = factor_repr.validate_factor_allocation(prime_counts, problem_sizes)
            
            # 计算违反数量
            violations = 0
            if not validation.get("product_constraint", True):
                violations += 1
            if not validation.get("capacity_constraint", True):
                violations += 1
            if not validation.get("spatial_constraint", True):
                violations += 1
            
            return violations
            
        except Exception as e:
            print(f"约束违反检查出错: {e}")
            return 3  # 出错时假设所有约束都违反
    
    def _evaluate_action_quality(self, action: torch.Tensor, problem_sizes: Dict[str, int]) -> float:
        """
        评估动作质量（简化版）
        
        基于以下指标：
        1. 动作的数值稳定性
        2. 分布的合理性
        3. 与问题大小的匹配度
        """
        try:
            # 数值稳定性
            stability_score = 1.0 / (1.0 + torch.std(action).item())
            
            # 分布合理性（避免极值）
            distribution_score = 1.0 - torch.mean(torch.abs(action)).item() / 10.0
            distribution_score = max(0.0, min(1.0, distribution_score))
            
            # 与问题大小的匹配度（简化版）
            problem_complexity = np.log10(np.prod(list(problem_sizes.values())))
            action_complexity = torch.mean(torch.abs(action)).item()
            complexity_match = 1.0 / (1.0 + abs(problem_complexity - action_complexity))
            
            # 综合质量分数
            quality_score = (stability_score + distribution_score + complexity_match) / 3.0
            
            return quality_score
            
        except:
            return 0.0
    
    def run_all_tests(self) -> Dict[str, Any]:
        """
        运行所有测试
        """
        print("🚀 开始PMDP-QGPO算法综合测试")
        print("="*60)
        
        # 运行各项测试
        self.test_pmdp_projector()
        self.test_feasibility_loss_convergence()
        self.test_qgpo_pmdp_integration()
        self.test_overall_performance()
        
        # 生成测试报告
        self.generate_test_report()
        
        print("\n✅ 所有测试完成！")
        return self.test_results
    
    def generate_test_report(self):
        """
        生成测试报告
        """
        report_path = os.path.join(self.test_dir, "pmdp_qgpo_test_report.json")
        
        with open(report_path, 'w') as f:
            json.dump(self.test_results, f, indent=2, default=str)
        
        print(f"\n📊 测试报告已保存到: {report_path}")
        
        # 打印摘要
        print("\n" + "="*60)
        print("PMDP-QGPO 测试摘要")
        print("="*60)
        
        if 'pmdp_projector' in self.test_results:
            projector_results = self.test_results['pmdp_projector']
            avg_violation_reduction = np.mean([
                r['violation_reduction_rate'] for r in projector_results.values()
            ])
            avg_feasible_rate = np.mean([
                r['feasible_rate_after'] for r in projector_results.values()
            ])
            print(f"📐 PMDP投影器:")
            print(f"   平均约束违反减少: {avg_violation_reduction:.1%}")
            print(f"   平均可行率: {avg_feasible_rate:.1%}")
        
        if 'feasibility_convergence' in self.test_results:
            conv_results = self.test_results['feasibility_convergence']
            print(f"📈 可行性损失收敛:")
            print(f"   损失减少: {conv_results['feasibility_loss_reduction']:.1%}")
            print(f"   收敛率: {conv_results['convergence_rate']:.3f}")
        
        if 'qgpo_pmdp_integration' in self.test_results:
            integration_results = self.test_results['qgpo_pmdp_integration']
            if 'constraint_improvement' in integration_results:
                print(f"🔗 QGPO-PMDP集成:")
                print(f"   约束准确性改进: {integration_results['constraint_improvement']:.3f}")
                print(f"   奖励改进: {integration_results['reward_improvement']:.3f}")
        
        if 'overall_performance' in self.test_results:
            perf_results = self.test_results['overall_performance']
            avg_satisfaction = np.mean([
                r['constraint_satisfaction_rate'] for r in perf_results.values()
            ])
            avg_quality = np.mean([
                r['avg_action_quality'] for r in perf_results.values()
            ])
            print(f"🎯 整体性能:")
            print(f"   平均约束满足率: {avg_satisfaction:.1%}")
            print(f"   平均动作质量: {avg_quality:.3f}")
        
        print("="*60)


def main():
    """主测试函数"""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    tester = PMDPQGPOTester(device=device)
    results = tester.run_all_tests()
    
    return results


if __name__ == "__main__":
    main()