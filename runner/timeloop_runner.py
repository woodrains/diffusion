import os
import shutil
import subprocess
import yaml
import hashlib
import json
import time
import multiprocessing as mp
from subprocess import Popen, PIPE
from typing import Dict, Any, Optional, List
from concurrent.futures import ProcessPoolExecutor, as_completed


class TimeloopRunner:
    """
    负责调用 timeloop-model 进行评估：
    - 每次调用前注入 rtl_pilot 环境专用 PATH/LD_LIBRARY_PATH（不改变全局环境）
    - 校验可执行 timeloop-model 是否存在
    - 解析 timeloop-model.stats.txt，返回非零有效指标
    - 提供超时、重试与错误日志
    """

    def __init__(
        self,
        workdir: str,
        timeout_seconds: int = 120,
        max_retries: int = 1,
        timeloop_root: Optional[str] = None,
        force_conda_env: Optional[str] = None,
    ) -> None:
        self.workdir = workdir
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        # 支持环境变量覆盖或默认路径
        self.timeloop_root = timeloop_root or os.getenv(
            'TIMELOOP_ROOT', "/root/Soter_v4/Soter_v4/timeloop-v2.0"
        )
        self.force_conda_env = force_conda_env

    def _build_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        
        # 放宽conda校验：仅在明确指定时强制检查
        if self.force_conda_env:
            conda_env = env.get("CONDA_DEFAULT_ENV", "")
            if conda_env != self.force_conda_env:
                raise RuntimeError(
                    f"要求在 {self.force_conda_env} 环境运行（当前: {conda_env}）"
                )
        
        # 仅在子进程中注入PATH和LD_LIBRARY_PATH，不改变全局环境
        env["PATH"] = f"{self.timeloop_root}/bin:" + env.get("PATH", "")
        env["LD_LIBRARY_PATH"] = f"{self.timeloop_root}/lib:" + env.get("LD_LIBRARY_PATH", "")
        return env

    def _which_timeloop(self, env: Dict[str, str]) -> str:
        timeloop_path = shutil.which("timeloop-model", path=env.get("PATH", None))
        if timeloop_path is None:
            raise FileNotFoundError(
                "未找到 timeloop-model 可执行文件。请检查 timeloop-v2.0 的安装与路径注入。"
            )
        return timeloop_path

    def _run_once(self, env: Dict[str, str]) -> str:
        cmd = [
            "timeloop-model",
            os.path.join(self.workdir, "arch.yaml"),
            os.path.join(self.workdir, "problem.yaml"),
            os.path.join(self.workdir, "map.yaml"),
        ]
        sparse_path = os.path.join(self.workdir, "sparse.yaml")
        if os.path.exists(sparse_path):
            cmd.append(sparse_path)
        process = Popen(cmd, stdout=PIPE, stderr=PIPE, cwd=self.workdir, env=env)
        try:
            stdout, stderr = process.communicate(timeout=self.timeout_seconds)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
            raise TimeoutError(
                f"timeloop-model 超时（>{self.timeout_seconds}s）。stderr=\n{stderr.decode(errors='ignore')}\nCMD= {' '.join(cmd)}"
            )
        if process.returncode != 0:
            raise RuntimeError(
                f"timeloop-model 返回码非0：{process.returncode}\nSTDERR=\n{stderr.decode(errors='ignore')}\nSTDOUT=\n{stdout.decode(errors='ignore')}\nCMD= {' '.join(cmd)}"
            )
        return stdout.decode(errors='ignore')

    def _parse_stats(self) -> Dict[str, float]:
        stats_path = os.path.join(self.workdir, "timeloop-model.stats.txt")
        if not os.path.exists(stats_path):
            raise FileNotFoundError(f"未找到统计文件: {stats_path}")
        
        metrics: Dict[str, float] = {}
        with open(stats_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split(":")
                if len(parts) < 2:
                    continue
                key = parts[0].strip().lower()
                try:
                    value_str = parts[1].strip().split()[0]
                    value = float(value_str)
                except Exception:
                    continue
                metrics[key] = value
        
        # 常见字段名兼容与标准化
        cycles = metrics.get("cycles", metrics.get("latency", 0.0))
        energy = metrics.get("energy", metrics.get("total_energy", 0.0))
        area = metrics.get("area", metrics.get("total_area", 0.0))
        
        # 🔥 修复：正确解析utilization字段
        # 原来的代码错误地用 compute_cycles / cycles 估算，这通常等于1.0
        # 现在直接从timeloop输出中读取真实的utilization值
        utilization = metrics.get("utilization", 0.0)
        
        # 如果没有找到utilization字段，尝试其他可能的字段名
        if utilization <= 0:
            utilization = metrics.get("util", metrics.get("efficiency", 0.0))
        
        # 计算真实MACs（从problem.yaml读取）
        macs = self._calculate_macs_from_problem()
        energy_per_compute = energy / max(macs, 1.0)
        
        # 非零校验
        if cycles <= 0 or energy <= 0:
            raise ValueError(
                f"Timeloop统计无效（cycles={cycles}, energy={energy}, area={area}）。可能未注入正确版本或配置异常。"
            )
        
        return {
            "cycles": float(cycles),
            "latency": float(cycles),
            "energy": float(energy), 
            "area": float(area),
            "edp": float(cycles) * float(energy),
            "utilization": float(utilization),
            "energy_per_compute": float(energy_per_compute),
            "macs": float(macs),
        }

    def run(self) -> Dict[str, float]:
        env = self._build_env()
        self._which_timeloop(env)
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                self._run_once(env)
                return self._parse_stats()
            except Exception as e:
                last_err = e
        assert last_err is not None
        raise last_err
    
    def _calculate_macs_from_problem(self) -> float:
        """从 problem.yaml 计算真实的 MACs"""
        problem_path = os.path.join(self.workdir, "problem.yaml")
        if not os.path.exists(problem_path):
            return 1.0  # 默认值，避免除零
        
        try:
            with open(problem_path, 'r') as f:
                problem_config = yaml.safe_load(f)
            
            if 'problem' in problem_config and 'instance' in problem_config['problem']:
                instance = problem_config['problem']['instance']
                
                # 卷积层的MACs计算：R * S * P * Q * N * K * C
                R = instance.get('R', 1)
                S = instance.get('S', 1) 
                P = instance.get('P', 1)
                Q = instance.get('Q', 1)
                N = instance.get('N', 1)
                K = instance.get('K', 1)
                C = instance.get('C', 1)
                
                macs = float(R * S * P * Q * N * K * C)
                return max(macs, 1.0)  # 至少为1
            
        except Exception as e:
            print(f"[警告] 解析problem.yaml计算MACs失败: {e}")
        
        return 1.0  # 默认值
    
    def _compute_config_hash(self) -> str:
        """计算配置文件的SHA256哈希用于缓存"""
        hasher = hashlib.sha256()
        
        # 按固定顺序读取配置文件
        config_files = ["arch.yaml", "problem.yaml", "map.yaml"]
        for config_file in config_files:
            file_path = os.path.join(self.workdir, config_file)
            if os.path.exists(file_path):
                with open(file_path, 'rb') as f:
                    hasher.update(f.read())
        
        # 检查sparse.yaml
        sparse_path = os.path.join(self.workdir, "sparse.yaml")
        if os.path.exists(sparse_path):
            with open(sparse_path, 'rb') as f:
                hasher.update(f.read())
        
        return hasher.hexdigest()


class CachedTimeloopRunner(TimeloopRunner):
    """带SHA256缓存的TimeloopRunner"""
    
    def __init__(self, *args, cache_file: str = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache_file = cache_file or "/tmp/timeloop_cache.json"
        self.cache = self._load_cache()
        self.cache_hits = 0
        self.cache_misses = 0
    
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
    
    def run(self) -> Dict[str, float]:
        """带缓存的运行"""
        # 计算配置哈希
        config_hash = self._compute_config_hash()
        
        # 检查缓存
        if config_hash in self.cache:
            self.cache_hits += 1
            print(f"[CACHE HIT] 使用缓存结果: {config_hash[:16]}...")
            return self.cache[config_hash]['metrics']
        
        # 缓存未命中，运行仿真
        self.cache_misses += 1
        print(f"[CACHE MISS] 运行新仿真: {config_hash[:16]}...")
        start_time = time.time()
        
        try:
            metrics = super().run()
            duration = time.time() - start_time
            
            # 存储到缓存
            cache_entry = {
                'metrics': metrics,
                'cached_at': time.time(),
                'duration': duration
            }
            
            self.cache[config_hash] = cache_entry
            self._save_cache()
            
            print(f"[CACHE STORE] 仿真耗时: {duration:.2f}s")
            return metrics
            
        except Exception as e:
            print(f"[CACHE ERROR] 仿真失败: {e}")
            raise
    
    def get_cache_stats(self) -> Dict[str, int]:
        """获取缓存统计"""
        return {
            'hits': self.cache_hits,
            'misses': self.cache_misses,
            'total_entries': len(self.cache),
            'hit_rate': self.cache_hits / max(1, self.cache_hits + self.cache_misses)
        }


def batch_run_timeloop(workdirs: List[str], max_workers: int = 4, 
                      timeout_seconds: int = 120, **runner_kwargs) -> List[Dict[str, Any]]:
    """
    并行批量运行timeloop仿真
    
    Args:
        workdirs: 工作目录列表
        max_workers: 最大并行进程数
        timeout_seconds: 每个任务的超时时间
        **runner_kwargs: TimeloopRunner的其他参数
    
    Returns:
        结果列表，包含成功的metrics和失败的错误信息
    """
    
    def run_single(workdir: str) -> Dict[str, Any]:
        """单个仿真任务"""
        try:
            runner = CachedTimeloopRunner(
                workdir=workdir,
                timeout_seconds=timeout_seconds,
                **runner_kwargs
            )
            
            metrics = runner.run()
            
            return {
                'workdir': workdir,
                'success': True,
                'metrics': metrics,
                'error': None
            }
            
        except Exception as e:
            return {
                'workdir': workdir,
                'success': False,
                'metrics': None,
                'error': str(e)
            }
    
    # 使用进程池并行执行
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_workdir = {
            executor.submit(run_single, workdir): workdir 
            for workdir in workdirs
        }
        
        # 收集结果
        for future in as_completed(future_to_workdir):
            workdir = future_to_workdir[future]
            try:
                result = future.result(timeout=timeout_seconds * 1.5)
                results.append(result)
            except Exception as e:
                results.append({
                    'workdir': workdir,
                    'success': False,
                    'metrics': None,
                    'error': f"并行执行失败: {e}"
                })
    
    return results


if __name__ == "__main__":
    # 冒烟用法（不会实际执行），供开发者参考：
    # runner = TimeloopRunner(workdir="/path/to/tmp/config", timeout_seconds=120, max_retries=1)
    # print(runner.run())
    pass