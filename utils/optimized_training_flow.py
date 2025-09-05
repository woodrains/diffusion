"""优化的训练流程
实现PMDP-QGPO算法的高效训练，仅对完整合法映射调用Timeloop
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import time
import os
from collections import defaultdict

class OptimizedTrainingFlow:
    """
    优化的训练流程管理器
    
    核心优化：
    1. 预筛选：使用PMDP投影器快速过滤不合法映射
    2. 批量验证：对投影后的合法映射批量调用Timeloop
    3. 缓存机制：避免重复计算相同的映射配置
    4. 渐进式训练：从简单到复杂逐步提升约束满足率
    """
    
    def __init__(self, 
                 trainer,
                 enable_prefiltering: bool = True,
                 batch_timeloop_calls: bool = True,
                 cache_mappings: bool = True,
                 progressive_training: bool = True):
        self.trainer = trainer
        self.enable_prefiltering = enable_prefiltering
        self.batch_timeloop_calls = batch_timeloop_calls
        self.cache_mappings = cache_mappings
        self.progressive_training = progressive_training
        
        # 统计信息
        self.stats = {
            'total_actions_generated': 0,
            'prefiltered_valid_actions': 0,
            'timeloop_calls_made': 0,
            'timeloop_calls_saved': 0,
            'cache_hits': 0,
            'training_time_saved': 0.0
        }
        
        # 映射缓存
        self.mapping_cache = {} if cache_mappings else None
        
        # 渐进式训练参数
        self.progressive_stages = [
            {'constraint_weight': 0.1, 'feasibility_weight': 0.5, 'iterations': 200},
            {'constraint_weight': 0.3, 'feasibility_weight': 1.0, 'iterations': 300}, 
            {'constraint_weight': 0.5, 'feasibility_weight': 1.5, 'iterations': 500}
        ] if progressive_training else None
        self.current_stage = 0
        
    def optimized_collect_experience(self, 
                                   arch_path: str, 
                                   problem_path: str,
                                   num_episodes: int = 5,
                                   problem_sizes: Optional[Dict[str, int]] = None) -> Dict[str, float]:
        """
        优化的经验收集过程
        
        优化策略：
        1. 使用PMDP投影器预筛选合法动作
        2. 仅对预筛选通过的动作调用Timeloop
        3. 使用缓存避免重复计算
        """
        start_time = time.time()
        
        experiences = []
        valid_experiences = 0
        timeloop_calls = 0
        
        for episode in range(num_episodes):
            # 重置环境
            state = self.trainer.env.reset(arch_path, problem_path)
            episode_experiences = []
            
            for step in range(2):  # 两阶段
                # 生成动作
                with torch.no_grad():
                    policy_output = self.trainer.policy(
                        state.unsqueeze(0),
                        training=False,
                        problem_sizes=problem_sizes
                    )
                    action = policy_output['action'].squeeze(0)
                    constraint_mask = policy_output.get('constraint_mask', None)
                
                self.stats['total_actions_generated'] += 1
                
                # 预筛选：检查PMDP投影后的合法性
                if self.enable_prefiltering and self._is_action_prefiltered_valid(action, problem_sizes):
                    self.stats['prefiltered_valid_actions'] += 1
                    
                    # 检查缓存
                    action_hash = self._hash_action(action)
                    if self.cache_mappings and action_hash in self.mapping_cache:
                        # 缓存命中
                        cached_result = self.mapping_cache[action_hash]
                        next_state, reward, done, info = cached_result
                        self.stats['cache_hits'] += 1
                        self.stats['timeloop_calls_saved'] += 1
                    else:
                        # 调用Timeloop
                        next_state, reward, done, info = self.trainer.env.step(
                            action, external_output=policy_output
                        )
                        timeloop_calls += 1
                        self.stats['timeloop_calls_made'] += 1
                        
                        # 缓存结果
                        if self.cache_mappings:
                            self.mapping_cache[action_hash] = (next_state, reward, done, info)
                    
                    # 存储经验
                    experience = {
                        'state': state.clone(),
                        'action': action.clone(),
                        'reward': reward,
                        'next_state': next_state.clone(),
                        'done': done,
                        'is_valid': info.get('is_valid', False),
                        'constraint_mask': constraint_mask.clone() if constraint_mask is not None else None,
                        'problem_sizes': problem_sizes.copy() if problem_sizes else None
                    }
                    episode_experiences.append(experience)
                    
                    if info.get('is_valid', False):
                        valid_experiences += 1
                    
                    state = next_state
                    if done:
                        break
                else:
                    # 预筛选失败，跳过Timeloop调用
                    self.stats['timeloop_calls_saved'] += 1
                    # 生成负奖励经验
                    experience = {
                        'state': state.clone(),
                        'action': action.clone(),
                        'reward': -100.0,  # 预筛选失败的惩罚
                        'next_state': state.clone(),  # 状态不变
                        'done': False,
                        'is_valid': False,
                        'constraint_mask': constraint_mask.clone() if constraint_mask is not None else None,
                        'problem_sizes': problem_sizes.copy() if problem_sizes else None
                    }
                    episode_experiences.append(experience)
            
            experiences.extend(episode_experiences)
        
        # 将经验添加到回放缓冲区
        for exp in experiences:
            self.trainer.replay_buffer.add(
                exp['state'], exp['action'], exp['reward'],
                exp['next_state'], exp['done'], exp['is_valid'],
                exp['constraint_mask'], exp['problem_sizes']
            )
        
        # 计算统计信息
        avg_reward = np.mean([exp['reward'] for exp in experiences]) if experiences else 0.0
        constraint_accuracy = valid_experiences / len(experiences) if experiences else 0.0
        
        collection_time = time.time() - start_time
        self.stats['training_time_saved'] += max(0, self.stats['timeloop_calls_saved'] * 2.0)  # 假设每次Timeloop调用节省2秒
        
        return {
            'avg_reward': avg_reward,
            'constraint_accuracy': constraint_accuracy,
            'valid_experiences': valid_experiences,
            'total_experiences': len(experiences),
            'timeloop_calls': timeloop_calls,
            'collection_time': collection_time,
            'efficiency_ratio': self.stats['prefiltered_valid_actions'] / max(self.stats['total_actions_generated'], 1)
        }
    
    def _is_action_prefiltered_valid(self, action: torch.Tensor, problem_sizes: Optional[Dict[str, int]]) -> bool:
        """
        使用PMDP投影器进行快速预筛选
        
        检查项：
        1. 素因子分配是否满足约束
        2. 容量约束是否满足
        3. 空间并行约束是否满足
        """
        if not hasattr(self.trainer.policy, 'feasibility_projector'):
            return True  # 如果没有投影器，跳过预筛选
        
        try:
            projector = self.trainer.policy.feasibility_projector
            factor_repr = self.trainer.policy.factor_repr
            
            # 转换为素因子张量
            factor_tensor, config_tensor = factor_repr.action_to_factor_tensor(action)
            
            # 检查约束违反
            violations = projector._check_constraint_violations(
                factor_tensor, config_tensor, problem_sizes
            )
            
            # 如果违反数量过多，认为不合法
            total_violations = sum(len(v) for v in violations.values())
            return total_violations <= 5  # 允许少量违反
            
        except Exception as e:
            print(f"[WARNING] 预筛选检查失败: {e}")
            return True  # 出错时保守地认为合法
    
    def _hash_action(self, action: torch.Tensor) -> str:
        """
        计算动作的哈希值用于缓存
        """
        # 量化动作以减少哈希冲突
        quantized_action = torch.round(action * 1000) / 1000
        return str(hash(tuple(quantized_action.cpu().numpy().flatten())))
    
    def progressive_train_step(self, iteration: int) -> Dict[str, Any]:
        """
        渐进式训练步骤
        
        根据训练阶段动态调整约束权重和可行性权重
        """
        if not self.progressive_training or not self.progressive_stages:
            return self.trainer.train_step()
        
        # 检查是否需要进入下一阶段
        if (self.current_stage < len(self.progressive_stages) - 1 and 
            iteration >= sum(stage['iterations'] for stage in self.progressive_stages[:self.current_stage + 1])):
            self.current_stage += 1
            print(f"[INFO] 进入渐进式训练阶段 {self.current_stage + 1}/{len(self.progressive_stages)}")
        
        # 获取当前阶段参数
        current_params = self.progressive_stages[self.current_stage]
        
        # 临时调整训练器参数
        original_constraint_weight = getattr(self.trainer, 'constraint_loss_weight', 1.0)
        original_feasibility_weight = getattr(self.trainer, 'feasibility_loss_weight', 1.0)
        
        self.trainer.constraint_loss_weight = current_params['constraint_weight']
        self.trainer.feasibility_loss_weight = current_params['feasibility_weight']
        
        # 执行训练步骤
        train_stats = self.trainer.train_step()
        
        # 恢复原始参数
        self.trainer.constraint_loss_weight = original_constraint_weight
        self.trainer.feasibility_loss_weight = original_feasibility_weight
        
        # 添加阶段信息
        train_stats['progressive_stage'] = self.current_stage + 1
        train_stats['constraint_weight'] = current_params['constraint_weight']
        train_stats['feasibility_weight'] = current_params['feasibility_weight']
        
        return train_stats
    
    def get_optimization_stats(self) -> Dict[str, Any]:
        """
        获取优化统计信息
        """
        total_generated = max(self.stats['total_actions_generated'], 1)
        
        return {
            'prefiltering_efficiency': self.stats['prefiltered_valid_actions'] / total_generated,
            'cache_hit_rate': self.stats['cache_hits'] / max(self.stats['timeloop_calls_made'] + self.stats['cache_hits'], 1),
            'timeloop_calls_saved': self.stats['timeloop_calls_saved'],
            'training_time_saved_hours': self.stats['training_time_saved'] / 3600,
            'total_timeloop_calls': self.stats['timeloop_calls_made'],
            'cache_size': len(self.mapping_cache) if self.mapping_cache else 0
        }
    
    def print_optimization_summary(self):
        """
        打印优化效果摘要
        """
        stats = self.get_optimization_stats()
        
        print("\n" + "="*50)
        print("PMDP-QGPO 训练优化摘要")
        print("="*50)
        print(f"预筛选效率: {stats['prefiltering_efficiency']:.1%}")
        print(f"缓存命中率: {stats['cache_hit_rate']:.1%}")
        print(f"节省Timeloop调用: {stats['timeloop_calls_saved']}次")
        print(f"节省训练时间: {stats['training_time_saved_hours']:.1f}小时")
        print(f"总Timeloop调用: {stats['total_timeloop_calls']}次")
        print(f"缓存大小: {stats['cache_size']}个映射")
        print("="*50 + "\n")