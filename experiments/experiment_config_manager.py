"""
实验配置与工件管理系统
支持集中化配置、仿真目录哈希、指标索引等功能
"""

import os
import json
import yaml
import hashlib
import shutil
import time
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, asdict
import pickle
from pathlib import Path


@dataclass
class ExperimentConfig:
    """实验配置数据类"""
    
    # 基础信息
    experiment_name: str
    algorithm: str  # "qgpo", "soter_baseline"
    architecture: str  # "eyeriss"
    workload: str  # "resnet50", "vgg16"
    
    # 模型配置
    use_diffusion: bool = True
    cfg_scale: float = 1.5
    constraint_temperature: float = 0.1
    state_dim: int = 252
    action_dim: int = 336
    hidden_dim: int = 256
    
    # 训练配置
    lr_policy: float = 1e-4
    lr_q: float = 1e-3
    batch_size: int = 32
    gamma: float = 0.95
    tau: float = 0.005
    num_iterations: int = 1000
    
    # 环境配置
    timeloop_timeout: int = 60
    max_retries: int = 2
    enable_cache: bool = True
    
    # 评估配置
    eval_freq: int = 100
    num_eval_episodes: int = 20
    
    # 路径配置
    arch_path: str = ""
    problem_path: str = ""
    output_dir: str = ""


class ExperimentConfigManager:
    """实验配置管理器"""
    
    def __init__(self, base_dir: str = "/root/GRL-tensortuing/experiment930/experiments"):
        self.base_dir = Path(base_dir)
        self.config_dir = self.base_dir / "configs"
        self.artifacts_dir = self.base_dir / "artifacts" 
        self.index_file = self.base_dir / "experiment_index.json"
        
        # 创建目录
        for dir_path in [self.config_dir, self.artifacts_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # 加载或创建实验索引
        self.experiment_index = self._load_experiment_index()
    
    def _load_experiment_index(self) -> Dict[str, Any]:
        """加载实验索引"""
        if self.index_file.exists():
            with open(self.index_file, 'r') as f:
                return json.load(f)
        return {"experiments": {}, "created": time.time()}
    
    def _save_experiment_index(self):
        """保存实验索引"""
        with open(self.index_file, 'w') as f:
            json.dump(self.experiment_index, f, indent=2)
    
    def create_experiment(self, config: ExperimentConfig) -> str:
        """创建新实验，返回实验ID"""
        
        # 生成实验ID
        experiment_id = self._generate_experiment_id(config)
        
        # 创建实验目录
        exp_dir = self.artifacts_dir / experiment_id
        exp_dir.mkdir(exist_ok=True)
        
        # 保存配置
        config_path = self.config_dir / f"{experiment_id}.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(asdict(config), f, default_flow_style=False)
        
        # 更新索引
        self.experiment_index["experiments"][experiment_id] = {
            "config_path": str(config_path),
            "artifacts_dir": str(exp_dir),
            "created_time": time.time(),
            "status": "created",
            "config_hash": self._hash_config(config)
        }
        self._save_experiment_index()
        
        print(f"🆔 实验ID: {experiment_id}")
        print(f"📁 配置文件: {config_path}")
        print(f"📂 工件目录: {exp_dir}")
        
        return experiment_id
    
    def _generate_experiment_id(self, config: ExperimentConfig) -> str:
        """生成实验ID"""
        # 基于核心配置生成唯一标识符
        key_parts = [
            config.experiment_name,
            config.algorithm, 
            config.architecture,
            config.workload,
            str(config.use_diffusion),
            str(config.cfg_scale),
            str(config.lr_policy)
        ]
        
        key_str = "_".join(key_parts)
        timestamp = int(time.time())
        
        return f"{key_str}_{timestamp}"
    
    def _hash_config(self, config: ExperimentConfig) -> str:
        """计算配置哈希"""
        config_str = json.dumps(asdict(config), sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]
    
    def get_simulation_dir(self, experiment_id: str, state_action_hash: str) -> str:
        """获取仿真目录路径"""
        exp_info = self.experiment_index["experiments"].get(experiment_id)
        if not exp_info:
            raise ValueError(f"实验ID不存在: {experiment_id}")
        
        sim_dir = Path(exp_info["artifacts_dir"]) / "simulations" / state_action_hash
        sim_dir.mkdir(parents=True, exist_ok=True)
        
        return str(sim_dir)
    
    def index_simulation_result(self, 
                              experiment_id: str,
                              state_action_hash: str, 
                              metrics: Dict[str, float],
                              config_files: List[str]):
        """索引仿真结果"""
        
        # 创建指标索引条目
        index_entry = {
            "experiment_id": experiment_id,
            "state_action_hash": state_action_hash,
            "metrics": metrics,
            "config_files": config_files,
            "timestamp": time.time()
        }
        
        # 添加到仿真索引
        sim_index_path = self.base_dir / "simulation_index.json"
        
        if sim_index_path.exists():
            with open(sim_index_path, 'r') as f:
                sim_index = json.load(f)
        else:
            sim_index = {"simulations": []}
        
        sim_index["simulations"].append(index_entry)
        
        # 保持索引大小合理（最多保留1万条）
        if len(sim_index["simulations"]) > 10000:
            sim_index["simulations"] = sim_index["simulations"][-10000:]
        
        with open(sim_index_path, 'w') as f:
            json.dump(sim_index, f)
    
    def get_experiment_artifacts(self, experiment_id: str) -> Dict[str, Any]:
        """获取实验的所有工件"""
        exp_info = self.experiment_index["experiments"].get(experiment_id)
        if not exp_info:
            return {}
        
        artifacts_dir = Path(exp_info["artifacts_dir"])
        
        artifacts = {
            "experiment_id": experiment_id,
            "config_path": exp_info["config_path"],
            "logs": [],
            "checkpoints": [],
            "simulations": []
        }
        
        # 扫描日志文件
        logs_dir = artifacts_dir / "logs"
        if logs_dir.exists():
            artifacts["logs"] = [str(p) for p in logs_dir.glob("*.json")]
        
        # 扫描检查点
        checkpoints_dir = artifacts_dir / "checkpoints"
        if checkpoints_dir.exists():
            artifacts["checkpoints"] = [str(p) for p in checkpoints_dir.glob("*.pt")]
        
        # 扫描仿真目录
        sim_dir = artifacts_dir / "simulations"
        if sim_dir.exists():
            artifacts["simulations"] = [str(p) for p in sim_dir.iterdir() if p.is_dir()]
        
        return artifacts
    
    def list_experiments(self, algorithm: Optional[str] = None) -> List[Dict[str, Any]]:
        """列出所有实验"""
        experiments = []
        
        for exp_id, exp_info in self.experiment_index["experiments"].items():
            # 读取配置
            try:
                with open(exp_info["config_path"], 'r') as f:
                    config = yaml.safe_load(f)
                
                if algorithm is None or config.get("algorithm") == algorithm:
                    exp_summary = {
                        "experiment_id": exp_id,
                        "algorithm": config.get("algorithm"),
                        "architecture": config.get("architecture"), 
                        "workload": config.get("workload"),
                        "created_time": exp_info["created_time"],
                        "status": exp_info["status"],
                        "config_hash": exp_info["config_hash"]
                    }
                    experiments.append(exp_summary)
            except Exception as e:
                print(f"警告：读取实验{exp_id}配置失败: {e}")
        
        return sorted(experiments, key=lambda x: x["created_time"], reverse=True)
    
    def cleanup_old_experiments(self, keep_count: int = 50):
        """清理旧实验（保留最新的keep_count个）"""
        experiments = self.list_experiments()
        
        if len(experiments) <= keep_count:
            return
        
        # 删除最旧的实验
        to_delete = experiments[keep_count:]
        
        for exp in to_delete:
            exp_id = exp["experiment_id"]
            
            # 删除工件目录
            if exp_id in self.experiment_index["experiments"]:
                artifacts_dir = self.experiment_index["experiments"][exp_id]["artifacts_dir"]
                if os.path.exists(artifacts_dir):
                    shutil.rmtree(artifacts_dir)
                
                # 删除配置文件
                config_path = self.experiment_index["experiments"][exp_id]["config_path"]
                if os.path.exists(config_path):
                    os.remove(config_path)
                
                # 从索引中移除
                del self.experiment_index["experiments"][exp_id]
        
        self._save_experiment_index()
        print(f"🧹 清理了 {len(to_delete)} 个旧实验")


if __name__ == "__main__":
    print("测试实验配置管理器...")
    
    # 创建管理器
    manager = ExperimentConfigManager()
    
    # 创建测试配置
    config = ExperimentConfig(
        experiment_name="test_qgpo",
        algorithm="qgpo",
        architecture="eyeriss",
        workload="resnet50",
        use_diffusion=True,
        cfg_scale=1.5,
        lr_policy=1e-4
    )
    
    # 创建实验
    exp_id = manager.create_experiment(config)
    
    # 模拟仿真结果索引
    manager.index_simulation_result(
        exp_id,
        "abc123def456",
        {"edp": 1000000, "utilization": 0.75, "reward": -25.5},
        ["arch.yaml", "problem.yaml", "map.yaml"]
    )
    
    # 列出实验
    experiments = manager.list_experiments()
    print(f"实验数量: {len(experiments)}")
    
    # 获取工件
    artifacts = manager.get_experiment_artifacts(exp_id)
    print(f"工件信息: {artifacts}")
    
    print("✅ 实验配置管理器测试完成！")
