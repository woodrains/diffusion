# -*- coding: utf-8 -*-
"""
优化工具模块 - Timeloop调用效率优化
Optimization Utils Module - Timeloop Call Efficiency Optimization

提供缓存、并行处理和性能优化功能
Provides caching, parallel processing, and performance optimization features
"""

import os
import time
import pickle
import hashlib
import threading
import multiprocessing as mp
from typing import Dict, List, Tuple, Optional, Any, Callable
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from collections import OrderedDict
import numpy as np
import torch
import logging
from functools import wraps, lru_cache
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class CacheStats:
    """缓存统计信息"""
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    total_requests: int = 0
    
    @property
    def hit_rate(self) -> float:
        """命中率"""
        if self.total_requests == 0:
            return 0.0
        return self.hits / self.total_requests
    
    def reset(self):
        """重置统计"""
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.total_requests = 0


class LRUCache:
    """
    线程安全的LRU缓存实现
    Thread-safe LRU cache implementation
    """
    
    def __init__(self, capacity: int = 1000):
        self.capacity = capacity
        self.cache = OrderedDict()
        self.stats = CacheStats()
        self._lock = threading.RLock()
    
    def _make_key(self, *args, **kwargs) -> str:
        """生成缓存键"""
        key_data = {
            'args': args,
            'kwargs': sorted(kwargs.items())
        }
        key_str = str(key_data)
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def get(self, key: str) -> Optional[Any]:
        """获取缓存值"""
        with self._lock:
            self.stats.total_requests += 1
            
            if key in self.cache:
                # 移动到末尾（最近使用）
                value = self.cache.pop(key)
                self.cache[key] = value
                self.stats.hits += 1
                return value
            else:
                self.stats.misses += 1
                return None
    
    def put(self, key: str, value: Any):
        """存储缓存值"""
        with self._lock:
            if key in self.cache:
                # 更新现有值
                self.cache.pop(key)
            elif len(self.cache) >= self.capacity:
                # 移除最久未使用的项
                self.cache.popitem(last=False)
                self.stats.evictions += 1
            
            self.cache[key] = value
    
    def clear(self):
        """清空缓存"""
        with self._lock:
            self.cache.clear()
            self.stats.reset()
    
    def size(self) -> int:
        """缓存大小"""
        return len(self.cache)
    
    def get_stats(self) -> CacheStats:
        """获取统计信息"""
        return self.stats


class PersistentCache:
    """
    持久化缓存实现
    Persistent cache implementation
    """
    
    def __init__(self, cache_dir: str, max_size_mb: int = 1000):
        self.cache_dir = cache_dir
        self.max_size_mb = max_size_mb
        self.memory_cache = LRUCache(capacity=500)
        
        os.makedirs(cache_dir, exist_ok=True)
        
        # 清理过期缓存
        self._cleanup_old_cache()
    
    def _get_cache_path(self, key: str) -> str:
        """获取缓存文件路径"""
        return os.path.join(self.cache_dir, f"{key}.pkl")
    
    def _cleanup_old_cache(self, max_age_days: int = 7):
        """清理过期缓存文件"""
        try:
            current_time = time.time()
            max_age_seconds = max_age_days * 24 * 3600
            
            for filename in os.listdir(self.cache_dir):
                if filename.endswith('.pkl'):
                    filepath = os.path.join(self.cache_dir, filename)
                    file_age = current_time - os.path.getmtime(filepath)
                    
                    if file_age > max_age_seconds:
                        os.remove(filepath)
                        logger.debug(f"Removed old cache file: {filename}")
        
        except Exception as e:
            logger.warning(f"Cache cleanup failed: {e}")
    
    def get(self, key: str) -> Optional[Any]:
        """获取缓存值"""
        # 首先检查内存缓存
        value = self.memory_cache.get(key)
        if value is not None:
            return value
        
        # 检查磁盘缓存
        cache_path = self._get_cache_path(key)
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'rb') as f:
                    value = pickle.load(f)
                
                # 加载到内存缓存
                self.memory_cache.put(key, value)
                return value
            
            except Exception as e:
                logger.warning(f"Failed to load cache from {cache_path}: {e}")
                # 删除损坏的缓存文件
                try:
                    os.remove(cache_path)
                except:
                    pass
        
        return None
    
    def put(self, key: str, value: Any):
        """存储缓存值"""
        # 存储到内存缓存
        self.memory_cache.put(key, value)
        
        # 存储到磁盘缓存
        cache_path = self._get_cache_path(key)
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(value, f)
        
        except Exception as e:
            logger.warning(f"Failed to save cache to {cache_path}: {e}")
    
    def clear(self):
        """清空缓存"""
        self.memory_cache.clear()
        
        try:
            for filename in os.listdir(self.cache_dir):
                if filename.endswith('.pkl'):
                    os.remove(os.path.join(self.cache_dir, filename))
        except Exception as e:
            logger.warning(f"Failed to clear disk cache: {e}")


def cached_timeloop_call(cache: Optional[LRUCache] = None, 
                        persistent_cache: Optional[PersistentCache] = None):
    """
    Timeloop调用缓存装饰器
    Timeloop call caching decorator
    
    Args:
        cache: 内存缓存实例
        persistent_cache: 持久化缓存实例
    """
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # 生成缓存键
            if cache is not None:
                key = cache._make_key(*args, **kwargs)
            elif persistent_cache is not None:
                key = persistent_cache.memory_cache._make_key(*args, **kwargs)
            else:
                # 没有缓存，直接调用
                return func(*args, **kwargs)
            
            # 检查缓存
            result = None
            if persistent_cache is not None:
                result = persistent_cache.get(key)
            elif cache is not None:
                result = cache.get(key)
            
            if result is not None:
                logger.debug(f"Cache hit for {func.__name__}")
                return result
            
            # 缓存未命中，执行函数
            logger.debug(f"Cache miss for {func.__name__}, executing...")
            result = func(*args, **kwargs)
            
            # 存储结果
            if persistent_cache is not None:
                persistent_cache.put(key, result)
            elif cache is not None:
                cache.put(key, result)
            
            return result
        
        return wrapper
    return decorator


class ParallelExecutor:
    """
    并行执行器
    Parallel executor for batch processing
    """
    
    def __init__(self, 
                 max_workers: Optional[int] = None,
                 use_processes: bool = False,
                 timeout: Optional[float] = None):
        """
        初始化并行执行器
        
        Args:
            max_workers: 最大工作线程/进程数
            use_processes: 是否使用进程池（默认使用线程池）
            timeout: 任务超时时间
        """
        if max_workers is None:
            max_workers = min(32, (os.cpu_count() or 1) + 4)
        
        self.max_workers = max_workers
        self.use_processes = use_processes
        self.timeout = timeout
        
        logger.info(f"ParallelExecutor initialized: {max_workers} workers, "
                   f"{'processes' if use_processes else 'threads'}")
    
    def execute_batch(self, 
                     func: Callable,
                     tasks: List[Tuple],
                     progress_callback: Optional[Callable] = None) -> List[Any]:
        """
        批量执行任务
        
        Args:
            func: 要执行的函数
            tasks: 任务列表，每个任务是函数参数的元组
            progress_callback: 进度回调函数
        
        Returns:
            List: 结果列表
        """
        if not tasks:
            return []
        
        results = [None] * len(tasks)
        completed_count = 0
        
        executor_class = ProcessPoolExecutor if self.use_processes else ThreadPoolExecutor
        
        with executor_class(max_workers=self.max_workers) as executor:
            # 提交所有任务
            future_to_index = {}
            for i, task_args in enumerate(tasks):
                if isinstance(task_args, tuple):
                    future = executor.submit(func, *task_args)
                else:
                    future = executor.submit(func, task_args)
                future_to_index[future] = i
            
            # 收集结果
            for future in as_completed(future_to_index, timeout=self.timeout):
                index = future_to_index[future]
                
                try:
                    result = future.result()
                    results[index] = result
                    completed_count += 1
                    
                    if progress_callback:
                        progress_callback(completed_count, len(tasks))
                
                except Exception as e:
                    logger.error(f"Task {index} failed: {e}")
                    results[index] = None
                    completed_count += 1
                    
                    if progress_callback:
                        progress_callback(completed_count, len(tasks))
        
        return results
    
    def execute_batch_chunked(self,
                             func: Callable,
                             tasks: List[Tuple],
                             chunk_size: int = 100,
                             progress_callback: Optional[Callable] = None) -> List[Any]:
        """
        分块批量执行任务
        
        Args:
            func: 要执行的函数
            tasks: 任务列表
            chunk_size: 块大小
            progress_callback: 进度回调函数
        
        Returns:
            List: 结果列表
        """
        all_results = []
        total_tasks = len(tasks)
        
        for i in range(0, total_tasks, chunk_size):
            chunk = tasks[i:i + chunk_size]
            
            def chunk_progress(completed, total):
                overall_completed = i + completed
                if progress_callback:
                    progress_callback(overall_completed, total_tasks)
            
            chunk_results = self.execute_batch(func, chunk, chunk_progress)
            all_results.extend(chunk_results)
        
        return all_results


class PerformanceMonitor:
    """
    性能监控器
    Performance monitor for tracking execution metrics
    """
    
    def __init__(self):
        self.metrics = {
            'call_count': 0,
            'total_time': 0.0,
            'avg_time': 0.0,
            'min_time': float('inf'),
            'max_time': 0.0,
            'cache_hits': 0,
            'cache_misses': 0
        }
        self._lock = threading.Lock()
    
    def record_call(self, execution_time: float, cache_hit: bool = False):
        """记录函数调用"""
        with self._lock:
            self.metrics['call_count'] += 1
            self.metrics['total_time'] += execution_time
            self.metrics['avg_time'] = self.metrics['total_time'] / self.metrics['call_count']
            self.metrics['min_time'] = min(self.metrics['min_time'], execution_time)
            self.metrics['max_time'] = max(self.metrics['max_time'], execution_time)
            
            if cache_hit:
                self.metrics['cache_hits'] += 1
            else:
                self.metrics['cache_misses'] += 1
    
    def get_metrics(self) -> Dict[str, float]:
        """获取性能指标"""
        with self._lock:
            metrics = self.metrics.copy()
            
            # 计算缓存命中率
            total_requests = metrics['cache_hits'] + metrics['cache_misses']
            if total_requests > 0:
                metrics['cache_hit_rate'] = metrics['cache_hits'] / total_requests
            else:
                metrics['cache_hit_rate'] = 0.0
            
            return metrics
    
    def reset(self):
        """重置指标"""
        with self._lock:
            self.metrics = {
                'call_count': 0,
                'total_time': 0.0,
                'avg_time': 0.0,
                'min_time': float('inf'),
                'max_time': 0.0,
                'cache_hits': 0,
                'cache_misses': 0
            }


def performance_monitor(monitor: PerformanceMonitor):
    """
    性能监控装饰器
    Performance monitoring decorator
    
    Args:
        monitor: 性能监控器实例
    """
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            
            try:
                result = func(*args, **kwargs)
                cache_hit = False  # 可以通过其他方式检测缓存命中
            except Exception as e:
                execution_time = time.time() - start_time
                monitor.record_call(execution_time, cache_hit=False)
                raise e
            
            execution_time = time.time() - start_time
            monitor.record_call(execution_time, cache_hit=cache_hit)
            
            return result
        
        return wrapper
    return decorator


class BatchProcessor:
    """
    批处理器 - 优化Timeloop批量调用
    Batch processor for optimizing Timeloop batch calls
    """
    
    def __init__(self,
                 cache: Optional[LRUCache] = None,
                 persistent_cache: Optional[PersistentCache] = None,
                 parallel_executor: Optional[ParallelExecutor] = None,
                 performance_monitor: Optional[PerformanceMonitor] = None):
        """
        初始化批处理器
        
        Args:
            cache: 内存缓存
            persistent_cache: 持久化缓存
            parallel_executor: 并行执行器
            performance_monitor: 性能监控器
        """
        self.cache = cache
        self.persistent_cache = persistent_cache
        self.parallel_executor = parallel_executor
        self.performance_monitor = performance_monitor
        
        logger.info("BatchProcessor initialized with optimizations:")
        logger.info(f"  - Memory cache: {'✓' if cache else '✗'}")
        logger.info(f"  - Persistent cache: {'✓' if persistent_cache else '✗'}")
        logger.info(f"  - Parallel execution: {'✓' if parallel_executor else '✗'}")
        logger.info(f"  - Performance monitoring: {'✓' if performance_monitor else '✗'}")
    
    def process_batch(self,
                     func: Callable,
                     batch_data: List[Tuple],
                     use_cache: bool = True,
                     use_parallel: bool = True,
                     progress_callback: Optional[Callable] = None) -> List[Any]:
        """
        批量处理数据
        
        Args:
            func: 处理函数
            batch_data: 批量数据
            use_cache: 是否使用缓存
            use_parallel: 是否使用并行处理
            progress_callback: 进度回调
        
        Returns:
            List: 处理结果
        """
        if not batch_data:
            return []
        
        # 应用缓存装饰器
        if use_cache and (self.cache or self.persistent_cache):
            cached_func = cached_timeloop_call(
                cache=self.cache,
                persistent_cache=self.persistent_cache
            )(func)
        else:
            cached_func = func
        
        # 应用性能监控装饰器
        if self.performance_monitor:
            monitored_func = performance_monitor(self.performance_monitor)(cached_func)
        else:
            monitored_func = cached_func
        
        # 执行处理
        if use_parallel and self.parallel_executor and len(batch_data) > 1:
            # 并行处理
            results = self.parallel_executor.execute_batch(
                monitored_func,
                batch_data,
                progress_callback
            )
        else:
            # 串行处理
            results = []
            for i, task_args in enumerate(batch_data):
                try:
                    if isinstance(task_args, tuple):
                        result = monitored_func(*task_args)
                    else:
                        result = monitored_func(task_args)
                    results.append(result)
                except Exception as e:
                    logger.error(f"Task {i} failed: {e}")
                    results.append(None)
                
                if progress_callback:
                    progress_callback(i + 1, len(batch_data))
        
        return results
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        stats = {}
        
        if self.cache:
            memory_stats = self.cache.get_stats()
            stats['memory_cache'] = {
                'hits': memory_stats.hits,
                'misses': memory_stats.misses,
                'hit_rate': memory_stats.hit_rate,
                'size': self.cache.size()
            }
        
        if self.persistent_cache:
            disk_stats = self.persistent_cache.memory_cache.get_stats()
            stats['persistent_cache'] = {
                'hits': disk_stats.hits,
                'misses': disk_stats.misses,
                'hit_rate': disk_stats.hit_rate,
                'memory_size': self.persistent_cache.memory_cache.size(),
                'disk_files': len([f for f in os.listdir(self.persistent_cache.cache_dir) 
                                 if f.endswith('.pkl')])
            }
        
        return stats
    
    def get_performance_stats(self) -> Dict[str, float]:
        """获取性能统计信息"""
        if self.performance_monitor:
            return self.performance_monitor.get_metrics()
        return {}
    
    def clear_caches(self):
        """清空所有缓存"""
        if self.cache:
            self.cache.clear()
            logger.info("Memory cache cleared")
        
        if self.persistent_cache:
            self.persistent_cache.clear()
            logger.info("Persistent cache cleared")
    
    def reset_performance_stats(self):
        """重置性能统计"""
        if self.performance_monitor:
            self.performance_monitor.reset()
            logger.info("Performance statistics reset")


def create_optimized_batch_processor(config: Dict[str, Any]) -> BatchProcessor:
    """
    创建优化的批处理器
    
    Args:
        config: 配置字典
    
    Returns:
        BatchProcessor: 批处理器实例
    """
    # 创建缓存
    cache = None
    persistent_cache = None
    
    if config.get('enable_cache', True):
        cache_size = config.get('cache_size', 1000)
        cache = LRUCache(capacity=cache_size)
        logger.info(f"Memory cache created with capacity: {cache_size}")
        
        if config.get('enable_persistent_cache', True):
            cache_dir = config.get('cache_dir', './cache/timeloop')
            max_size_mb = config.get('cache_max_size_mb', 1000)
            persistent_cache = PersistentCache(cache_dir, max_size_mb)
            logger.info(f"Persistent cache created at: {cache_dir}")
    
    # 创建并行执行器
    parallel_executor = None
    if config.get('enable_parallel', True):
        max_workers = config.get('num_workers', None)
        use_processes = config.get('use_processes', False)
        timeout = config.get('timeout', 30.0)
        
        parallel_executor = ParallelExecutor(
            max_workers=max_workers,
            use_processes=use_processes,
            timeout=timeout
        )
    
    # 创建性能监控器
    performance_monitor = None
    if config.get('enable_monitoring', True):
        performance_monitor = PerformanceMonitor()
        logger.info("Performance monitoring enabled")
    
    # 创建批处理器
    batch_processor = BatchProcessor(
        cache=cache,
        persistent_cache=persistent_cache,
        parallel_executor=parallel_executor,
        performance_monitor=performance_monitor
    )
    
    return batch_processor