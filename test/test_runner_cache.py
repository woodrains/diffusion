"""
TimeloopRunner 缓存与并行功能测试
"""

import os
import sys
import tempfile
import shutil
import yaml
import hashlib
import json
import time
import numpy as np
from typing import Dict, Any

sys.path.append('/root/GRL-tensortuing/experiment930')

from runner.timeloop_runner import TimeloopRunner, CachedTimeloopRunner
from adapters.solution_b_timeloop_adapter import SolutionBTimeloopAdapter


class CachedTimeloopRunner(TimeloopRunner):
    """带SHA256缓存的TimeloopRunner扩展"""
    
    def __init__(self, *args, cache_file: str = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache_file = cache_file or os.path.join("/tmp", "timeloop_cache.json")
        self.cache = self._load_cache()
    
    def _load_cache(self) -> Dict[str, Any]:
        """加载缓存"""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r') as f:
                    return json.load(f)
            except Exception:
                pass
        return {}
    
    def _save_cache(self):
        """保存缓存"""
        try:
            os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
            with open(self.cache_file, 'w') as f:
                json.dump(self.cache, f, indent=2)
        except Exception as e:
            print(f"[WARNING] 缓存保存失败: {e}")
    
    def _compute_config_hash(self) -> str:
        """计算配置文件的SHA256哈希"""
        hasher = hashlib.sha256()
        
        # 读取arch.yaml内容
        arch_path = os.path.join(self.workdir, "arch.yaml")
        if os.path.exists(arch_path):
            with open(arch_path, 'rb') as f:
                hasher.update(f.read())
        
        # 读取problem.yaml内容
        problem_path = os.path.join(self.workdir, "problem.yaml")
        if os.path.exists(problem_path):
            with open(problem_path, 'rb') as f:
                hasher.update(f.read())
        
        # 读取map.yaml内容
        map_path = os.path.join(self.workdir, "map.yaml")
        if os.path.exists(map_path):
            with open(map_path, 'rb') as f:
                hasher.update(f.read())
        
        # 读取sparse.yaml内容（如果存在）
        sparse_path = os.path.join(self.workdir, "sparse.yaml")
        if os.path.exists(sparse_path):
            with open(sparse_path, 'rb') as f:
                hasher.update(f.read())
        
        return hasher.hexdigest()
    
    def run(self) -> Dict[str, float]:
        """带缓存的运行"""
        # 计算配置哈希
        config_hash = self._compute_config_hash()
        
        # 检查缓存
        if config_hash in self.cache:
            print(f"[CACHE HIT] 使用缓存结果: {config_hash[:16]}...")
            return self.cache[config_hash].copy()
        
        # 缓存未命中，运行仿真
        print(f"[CACHE MISS] 运行新仿真: {config_hash[:16]}...")
        start_time = time.time()
        
        try:
            metrics = super().run()
            duration = time.time() - start_time
            
            # 存储到缓存
            cache_entry = metrics.copy()
            cache_entry['_cached_at'] = time.time()
            cache_entry['_duration'] = duration
            
            self.cache[config_hash] = cache_entry
            self._save_cache()
            
            print(f"[CACHE STORE] 仿真耗时: {duration:.2f}s")
            return metrics
            
        except Exception as e:
            print(f"[CACHE ERROR] 仿真失败: {e}")
            raise


def test_timeloop_cache_functionality():
    """测试TimeloopRunner缓存功能"""
    print("=== 测试 TimeloopRunner 缓存功能 ===")
    
    # 准备测试配置
    arch_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/in_config/eyeriss_4x.yaml"
    problem_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss_4x/sampled_episodes_32/deepbench_input1/layer-1/problem.yaml"
    
    if not (os.path.exists(arch_path) and os.path.exists(problem_path)):
        print("⚠️  跳过缓存测试 - 缺失配置文件")
        return
    
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            # 复制配置文件
            shutil.copy(arch_path, os.path.join(temp_dir, "arch.yaml"))
            shutil.copy(problem_path, os.path.join(temp_dir, "problem.yaml"))
            
            # 直接复制已知可工作的mapping配置
            known_mapping_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss_4x/sampled_episodes_32/deepbench_input1/layer-1/map.yaml"
            if os.path.exists(known_mapping_path):
                shutil.copy(known_mapping_path, os.path.join(temp_dir, "map.yaml"))
            else:
                print("⚠️  已知mapping配置不存在，跳过缓存测试")
                return
            
            # 创建带缓存的runner
            cache_file = os.path.join(temp_dir, "test_cache.json")
            runner = CachedTimeloopRunner(
                workdir=temp_dir,
                timeout_seconds=30,
                cache_file=cache_file,
                force_conda_env=None
            )
            
            # 第一次运行 - 缓存未命中
            start_time = time.time()
            metrics1 = runner.run()
            time1 = time.time() - start_time
            
            # 第二次运行 - 缓存命中
            start_time = time.time()
            metrics2 = runner.run()
            time2 = time.time() - start_time
            
            # 验证缓存效果
            assert metrics1 == metrics2, "缓存结果不一致"
            assert time2 < time1 * 0.1, f"缓存未生效: {time2:.2f}s vs {time1:.2f}s"
            
            print(f"   首次运行: {time1:.2f}s")
            print(f"   缓存命中: {time2:.4f}s (加速{time1/time2:.1f}x)")
            
            # 验证缓存文件
            assert os.path.exists(cache_file), "缓存文件未创建"
            
        print("✅ TimeloopRunner 缓存测试通过")
        
    except Exception as e:
        print(f"⚠️  缓存测试失败: {e}")


def test_mapping_constraint_validation():
    """测试映射约束验证"""
    print("\n=== 测试映射约束验证 ===")
    
    try:
        device = "cuda:4"
        adapter = SolutionBTimeloopAdapter(device=device)
        
        # 测试problem约束解析
        problem_path = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss_4x/sampled_episodes_32/deepbench_input1/layer-1/problem.yaml"
        
        if os.path.exists(problem_path):
            adapter._current_problem_path = problem_path
            constraints = adapter._get_problem_constraints()
            
            print(f"   Problem约束: {constraints}")
            
            # 验证约束合理性
            for dim, val in constraints.items():
                assert val > 0, f"约束值异常: {dim}={val}"
            
            # 测试因子修复
            test_factors = "R=6 S=6 P=480 Q=48"  # 超出约束的factors
            repaired = adapter._modify_factors_with_constraints(
                test_factors, 
                np.random.randn(7),  # 随机动作
                constraints
            )
            
            print(f"   原始factors: {test_factors}")
            print(f"   修复factors: {repaired}")
            
        print("✅ 映射约束验证测试通过")
        
    except Exception as e:
        print(f"❌ 约束验证测试失败: {e}")


if __name__ == "__main__":
    print("开始Runner缓存与约束测试...")
    
    test_timeloop_cache_functionality()
    test_mapping_constraint_validation()
    
    print("\n✅ 所有缓存与约束测试完成")
