#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评估脚本 - 评估QGPO-Soter模型性能
Evaluation Script - Evaluate QGPO-Soter model performance

使用方法:
    python evaluate.py --checkpoint path/to/checkpoint.pth --config config.py
    python evaluate.py --experiment-dir path/to/experiment --mode comprehensive
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional, Tuple
import logging
from datetime import datetime
from collections import defaultdict

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入项目模块
from config import get_base_config, get_environment_config, get_qgpo_config
from algorithms import QGPOAlgorithm
from environment import QGPOEnvironment
from utils import Logger, MetricsTracker

# 设置matplotlib
plt.switch_backend('Agg')
sns.set_style("whitegrid")


class ModelEvaluator:
    """
    模型评估器 - 全面评估QGPO-Soter模型性能
    Model Evaluator - Comprehensive evaluation of QGPO-Soter model performance
    """
    
    def __init__(self, config: Dict[str, Any], logger: Optional[Logger] = None):
        self.config = config
        self.logger = logger or self._create_default_logger()
        
        # 创建环境和算法
        self.env = None
        self.algorithm = None
        
        # 评估结果存储
        self.evaluation_results = {}
        self.trajectories = []
        self.performance_metrics = defaultdict(list)
        
    def _create_default_logger(self) -> Logger:
        """创建默认日志记录器"""
        import tempfile
        temp_dir = tempfile.mkdtemp()
        return Logger(temp_dir)
        
    def setup_environment_and_algorithm(self):
        """设置环境和算法"""
        try:
            # 创建环境
            self.env = QGPOEnvironment(self.config)
            self.logger.info("Environment created successfully")
            
            # 创建算法
            self.algorithm = QGPOAlgorithm(
                config=self.config,
                logger=self.logger
            )
            self.logger.info("Algorithm created successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to setup environment and algorithm: {e}")
            raise
            
    def load_model(self, checkpoint_path: str):
        """加载模型"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
            
        try:
            self.algorithm.load_model(checkpoint_path)
            self.logger.info(f"Model loaded from: {checkpoint_path}")
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
            
    def evaluate_single_episode(self, episode_id: int, max_steps: int = 1000, 
                               save_trajectory: bool = True) -> Dict[str, Any]:
        """
        评估单个回合
        
        Args:
            episode_id: 回合ID
            max_steps: 最大步数
            save_trajectory: 是否保存轨迹
            
        Returns:
            Dict: 回合评估结果
        """
        state = self.env.reset()
        done = False
        step = 0
        total_reward = 0.0
        
        # 轨迹记录
        trajectory = {
            'episode_id': episode_id,
            'states': [],
            'actions': [],
            'rewards': [],
            'q_values': [],
            'performance_metrics': []
        }
        
        while not done and step < max_steps:
            # 获取动作和Q值
            with torch.no_grad():
                action = self.algorithm.select_action(state, deterministic=True)
                q_value = self.algorithm.compute_q_value(state, action)
                
            # 执行动作
            next_state, reward, done, info = self.env.step(action)
            
            # 记录轨迹
            if save_trajectory:
                trajectory['states'].append(state.copy() if isinstance(state, np.ndarray) else state)
                trajectory['actions'].append(action.copy() if isinstance(action, np.ndarray) else action)
                trajectory['rewards'].append(reward)
                trajectory['q_values'].append(q_value)
                trajectory['performance_metrics'].append(info.get('performance_metrics', {}))
                
            total_reward += reward
            state = next_state
            step += 1
            
        # 计算回合统计
        episode_result = {
            'episode_id': episode_id,
            'total_reward': total_reward,
            'episode_length': step,
            'success': info.get('success', False),
            'final_performance': info.get('performance_metrics', {}),
            'trajectory': trajectory if save_trajectory else None
        }
        
        return episode_result
        
    def evaluate_multiple_episodes(self, num_episodes: int = 100, 
                                 save_trajectories: bool = False) -> Dict[str, Any]:
        """
        评估多个回合
        
        Args:
            num_episodes: 回合数量
            save_trajectories: 是否保存轨迹
            
        Returns:
            Dict: 多回合评估结果
        """
        self.logger.info(f"Evaluating {num_episodes} episodes...")
        
        episode_results = []
        rewards = []
        lengths = []
        success_count = 0
        
        for episode_id in range(num_episodes):
            if episode_id % 10 == 0:
                self.logger.info(f"Episode {episode_id}/{num_episodes}")
                
            try:
                result = self.evaluate_single_episode(
                    episode_id, 
                    save_trajectory=save_trajectories
                )
                
                episode_results.append(result)
                rewards.append(result['total_reward'])
                lengths.append(result['episode_length'])
                
                if result['success']:
                    success_count += 1
                    
                # 收集性能指标
                final_perf = result['final_performance']
                for key, value in final_perf.items():
                    self.performance_metrics[key].append(value)
                    
            except Exception as e:
                self.logger.error(f"Failed to evaluate episode {episode_id}: {e}")
                continue
                
        # 计算统计量
        evaluation_summary = {
            'num_episodes': len(episode_results),
            'success_rate': success_count / len(episode_results) if episode_results else 0.0,
            'reward_stats': {
                'mean': np.mean(rewards) if rewards else 0.0,
                'std': np.std(rewards) if rewards else 0.0,
                'min': np.min(rewards) if rewards else 0.0,
                'max': np.max(rewards) if rewards else 0.0,
                'median': np.median(rewards) if rewards else 0.0
            },
            'length_stats': {
                'mean': np.mean(lengths) if lengths else 0.0,
                'std': np.std(lengths) if lengths else 0.0,
                'min': np.min(lengths) if lengths else 0.0,
                'max': np.max(lengths) if lengths else 0.0,
                'median': np.median(lengths) if lengths else 0.0
            },
            'performance_metrics': {}
        }
        
        # 计算性能指标统计
        for key, values in self.performance_metrics.items():
            if values:
                evaluation_summary['performance_metrics'][key] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'median': np.median(values)
                }
                
        return {
            'summary': evaluation_summary,
            'episode_results': episode_results
        }
        
    def benchmark_against_baseline(self, baseline_results: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        与基准方法对比
        
        Args:
            baseline_results: 基准结果
            
        Returns:
            Dict: 对比结果
        """
        if baseline_results is None:
            # 使用默认基准（随机策略或简单启发式）
            baseline_results = self._evaluate_baseline_policy()
            
        # 获取当前模型结果
        current_results = self.evaluate_multiple_episodes(num_episodes=50)
        
        # 计算改进
        improvements = {}
        
        current_perf = current_results['summary']['performance_metrics']
        baseline_perf = baseline_results.get('performance_metrics', {})
        
        for metric, current_stats in current_perf.items():
            if metric in baseline_perf:
                baseline_value = baseline_perf[metric]['mean']
                current_value = current_stats['mean']
                
                if baseline_value != 0:
                    improvement = (current_value - baseline_value) / abs(baseline_value) * 100
                    improvements[metric] = {
                        'baseline': baseline_value,
                        'current': current_value,
                        'improvement_percent': improvement
                    }
                    
        benchmark_result = {
            'current_results': current_results,
            'baseline_results': baseline_results,
            'improvements': improvements,
            'overall_improvement': np.mean([imp['improvement_percent'] for imp in improvements.values()])
        }
        
        return benchmark_result
        
    def _evaluate_baseline_policy(self) -> Dict[str, Any]:
        """
        评估基准策略（随机策略）
        
        Returns:
            Dict: 基准策略结果
        """
        self.logger.info("Evaluating baseline (random) policy...")
        
        baseline_rewards = []
        baseline_lengths = []
        baseline_performance = defaultdict(list)
        
        for episode in range(20):  # 较少的回合数
            state = self.env.reset()
            done = False
            step = 0
            total_reward = 0.0
            
            while not done and step < 1000:
                # 随机动作
                action = self.env.action_space.sample()
                next_state, reward, done, info = self.env.step(action)
                
                total_reward += reward
                state = next_state
                step += 1
                
            baseline_rewards.append(total_reward)
            baseline_lengths.append(step)
            
            # 收集性能指标
            final_perf = info.get('performance_metrics', {})
            for key, value in final_perf.items():
                baseline_performance[key].append(value)
                
        # 计算统计量
        performance_metrics = {}
        for key, values in baseline_performance.items():
            if values:
                performance_metrics[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values)
                }
                
        return {
            'reward_stats': {
                'mean': np.mean(baseline_rewards),
                'std': np.std(baseline_rewards)
            },
            'length_stats': {
                'mean': np.mean(baseline_lengths),
                'std': np.std(baseline_lengths)
            },
            'performance_metrics': performance_metrics
        }
        
    def analyze_action_distribution(self, num_episodes: int = 50) -> Dict[str, Any]:
        """
        分析动作分布
        
        Args:
            num_episodes: 分析的回合数
            
        Returns:
            Dict: 动作分布分析结果
        """
        self.logger.info(f"Analyzing action distribution over {num_episodes} episodes...")
        
        all_actions = []
        action_sequences = []
        
        for episode in range(num_episodes):
            state = self.env.reset()
            done = False
            episode_actions = []
            
            while not done:
                with torch.no_grad():
                    action = self.algorithm.select_action(state, deterministic=True)
                    
                all_actions.append(action)
                episode_actions.append(action)
                
                next_state, _, done, _ = self.env.step(action)
                state = next_state
                
            action_sequences.append(episode_actions)
            
        # 分析动作统计
        all_actions = np.array(all_actions)
        
        action_analysis = {
            'total_actions': len(all_actions),
            'action_mean': np.mean(all_actions, axis=0).tolist(),
            'action_std': np.std(all_actions, axis=0).tolist(),
            'action_min': np.min(all_actions, axis=0).tolist(),
            'action_max': np.max(all_actions, axis=0).tolist(),
            'action_sequences': action_sequences[:10]  # 保存前10个序列作为示例
        }
        
        return action_analysis
        
    def generate_evaluation_report(self, save_dir: str) -> str:
        """
        生成评估报告
        
        Args:
            save_dir: 保存目录
            
        Returns:
            str: 报告文件路径
        """
        os.makedirs(save_dir, exist_ok=True)
        
        self.logger.info("Generating comprehensive evaluation report...")
        
        # 1. 多回合评估
        multi_episode_results = self.evaluate_multiple_episodes(
            num_episodes=100, 
            save_trajectories=True
        )
        
        # 2. 基准对比
        benchmark_results = self.benchmark_against_baseline()
        
        # 3. 动作分析
        action_analysis = self.analyze_action_distribution()
        
        # 4. 生成可视化
        self._generate_evaluation_plots(save_dir, multi_episode_results, benchmark_results)
        
        # 5. 编译报告
        report = {
            'evaluation_timestamp': datetime.now().isoformat(),
            'config': self.config,
            'multi_episode_evaluation': multi_episode_results,
            'benchmark_comparison': benchmark_results,
            'action_analysis': action_analysis,
            'summary': self._generate_summary(multi_episode_results, benchmark_results)
        }
        
        # 保存报告
        report_file = os.path.join(save_dir, 'evaluation_report.json')
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
            
        # 生成文本摘要
        summary_file = os.path.join(save_dir, 'evaluation_summary.txt')
        self._generate_text_summary(report, summary_file)
        
        self.logger.info(f"Evaluation report saved to: {report_file}")
        return report_file
        
    def _generate_evaluation_plots(self, save_dir: str, multi_episode_results: Dict[str, Any],
                                 benchmark_results: Dict[str, Any]):
        """
        生成评估可视化图表
        
        Args:
            save_dir: 保存目录
            multi_episode_results: 多回合结果
            benchmark_results: 基准对比结果
        """
        plots_dir = os.path.join(save_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        
        # 1. 奖励分布
        rewards = [ep['total_reward'] for ep in multi_episode_results['episode_results']]
        
        plt.figure(figsize=(10, 6))
        plt.hist(rewards, bins=30, alpha=0.7, edgecolor='black')
        plt.xlabel('Episode Reward')
        plt.ylabel('Frequency')
        plt.title('Episode Reward Distribution')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(plots_dir, 'reward_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. 性能指标对比
        if 'improvements' in benchmark_results:
            improvements = benchmark_results['improvements']
            metrics = list(improvements.keys())
            improvement_values = [improvements[m]['improvement_percent'] for m in metrics]
            
            plt.figure(figsize=(12, 6))
            bars = plt.bar(metrics, improvement_values, alpha=0.7)
            plt.xlabel('Performance Metrics')
            plt.ylabel('Improvement (%)')
            plt.title('Performance Improvement vs Baseline')
            plt.xticks(rotation=45)
            plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
            
            # 添加数值标签
            for bar, value in zip(bars, improvement_values):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                        f'{value:.1f}%', ha='center', va='bottom')
                        
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, 'performance_improvement.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
        # 3. 回合长度分布
        lengths = [ep['episode_length'] for ep in multi_episode_results['episode_results']]
        
        plt.figure(figsize=(10, 6))
        plt.hist(lengths, bins=30, alpha=0.7, edgecolor='black')
        plt.xlabel('Episode Length')
        plt.ylabel('Frequency')
        plt.title('Episode Length Distribution')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(plots_dir, 'length_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
    def _generate_summary(self, multi_episode_results: Dict[str, Any],
                        benchmark_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        生成评估摘要
        
        Args:
            multi_episode_results: 多回合结果
            benchmark_results: 基准对比结果
            
        Returns:
            Dict: 评估摘要
        """
        summary = multi_episode_results['summary']
        
        evaluation_summary = {
            'overall_performance': {
                'success_rate': summary['success_rate'],
                'average_reward': summary['reward_stats']['mean'],
                'average_episode_length': summary['length_stats']['mean'],
                'reward_stability': 1.0 / (1.0 + summary['reward_stats']['std'])  # 稳定性指标
            },
            'performance_improvements': {},
            'key_findings': []
        }
        
        # 添加性能改进信息
        if 'improvements' in benchmark_results:
            improvements = benchmark_results['improvements']
            evaluation_summary['performance_improvements'] = {
                'overall_improvement': benchmark_results.get('overall_improvement', 0.0),
                'best_metric': max(improvements.items(), key=lambda x: x[1]['improvement_percent'])[0] if improvements else None,
                'worst_metric': min(improvements.items(), key=lambda x: x[1]['improvement_percent'])[0] if improvements else None
            }
            
        # 生成关键发现
        findings = []
        
        if summary['success_rate'] > 0.8:
            findings.append("High success rate indicates robust policy performance")
        elif summary['success_rate'] < 0.5:
            findings.append("Low success rate suggests need for further training")
            
        if summary['reward_stats']['std'] / summary['reward_stats']['mean'] < 0.2:
            findings.append("Low reward variance indicates stable performance")
            
        if benchmark_results.get('overall_improvement', 0) > 10:
            findings.append("Significant improvement over baseline methods")
            
        evaluation_summary['key_findings'] = findings
        
        return evaluation_summary
        
    def _generate_text_summary(self, report: Dict[str, Any], summary_file: str):
        """
        生成文本摘要报告
        
        Args:
            report: 完整报告
            summary_file: 摘要文件路径
        """
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("QGPO-Soter Model Evaluation Summary\n")
            f.write("=" * 50 + "\n\n")
            
            # 基本信息
            f.write(f"Evaluation Date: {report['evaluation_timestamp']}\n")
            f.write(f"Number of Episodes: {report['multi_episode_evaluation']['summary']['num_episodes']}\n\n")
            
            # 性能统计
            summary = report['multi_episode_evaluation']['summary']
            f.write("Performance Statistics:\n")
            f.write("-" * 25 + "\n")
            f.write(f"Success Rate: {summary['success_rate']:.2%}\n")
            f.write(f"Average Reward: {summary['reward_stats']['mean']:.4f} ± {summary['reward_stats']['std']:.4f}\n")
            f.write(f"Average Episode Length: {summary['length_stats']['mean']:.1f} ± {summary['length_stats']['std']:.1f}\n\n")
            
            # 性能改进
            if 'benchmark_comparison' in report:
                improvements = report['benchmark_comparison'].get('improvements', {})
                if improvements:
                    f.write("Performance Improvements vs Baseline:\n")
                    f.write("-" * 35 + "\n")
                    for metric, imp in improvements.items():
                        f.write(f"{metric}: {imp['improvement_percent']:+.1f}%\n")
                    f.write("\n")
                    
            # 关键发现
            key_findings = report['summary'].get('key_findings', [])
            if key_findings:
                f.write("Key Findings:\n")
                f.write("-" * 15 + "\n")
                for i, finding in enumerate(key_findings, 1):
                    f.write(f"{i}. {finding}\n")
                f.write("\n")
                
            # 性能指标详情
            perf_metrics = summary.get('performance_metrics', {})
            if perf_metrics:
                f.write("Detailed Performance Metrics:\n")
                f.write("-" * 30 + "\n")
                for metric, stats in perf_metrics.items():
                    f.write(f"{metric}: {stats['mean']:.4f} ± {stats['std']:.4f}\n")


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='QGPO-Soter Model Evaluation')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Model checkpoint path')
    parser.add_argument('--config', type=str, default='config.py',
                       help='Configuration file path')
    parser.add_argument('--output-dir', type=str, default='./evaluation_results',
                       help='Output directory for evaluation results')
    parser.add_argument('--mode', type=str, choices=['quick', 'comprehensive'], default='comprehensive',
                       help='Evaluation mode')
    parser.add_argument('--num-episodes', type=int, default=None,
                       help='Number of episodes to evaluate')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    
    args = parser.parse_args()
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger('Evaluation')
    
    # 设置设备
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    logger.info(f"Using device: {device}")
    
    try:
        # 加载配置
        if args.config.endswith('.py'):
            import importlib.util
            spec = importlib.util.spec_from_file_location("config", args.config)
            config_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(config_module)
            
            config = {}
            config.update(config_module.get_base_config())
            config.update(config_module.get_environment_config())
            config.update(config_module.get_qgpo_config())
        else:
            with open(args.config, 'r') as f:
                config = json.load(f)
                
        config['device'] = device
        
        # 创建输出目录
        os.makedirs(args.output_dir, exist_ok=True)
        
        # 创建评估器
        evaluator = ModelEvaluator(config)
        
        # 设置环境和算法
        evaluator.setup_environment_and_algorithm()
        
        # 加载模型
        evaluator.load_model(args.checkpoint)
        
        # 运行评估
        if args.mode == 'quick':
            num_episodes = args.num_episodes or 20
            results = evaluator.evaluate_multiple_episodes(num_episodes)
            
            # 保存快速评估结果
            results_file = os.path.join(args.output_dir, 'quick_evaluation.json')
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False, default=str)
                
            logger.info(f"Quick evaluation completed. Results saved to: {results_file}")
            
        else:  # comprehensive
            # 生成完整评估报告
            report_file = evaluator.generate_evaluation_report(args.output_dir)
            logger.info(f"Comprehensive evaluation completed. Report saved to: {report_file}")
            
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()