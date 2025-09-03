import os
import shutil
import subprocess
from subprocess import Popen, PIPE
from typing import Dict, Any, Optional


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
        timeloop_root: str = "/root/Soter_v4/Soter_v4/timeloop-v2.0",
    ) -> None:
        self.workdir = workdir
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.timeloop_root = timeloop_root

    def _build_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        # 必须在 rtl_pilot 环境运行
        conda_env = env.get("CONDA_DEFAULT_ENV", "")
        if conda_env != "rtl_pilot":
            raise RuntimeError(
                f"请在 rtl_pilot 环境运行（当前: {conda_env}）。例如：conda activate rtl_pilot）"
            )
        env["PATH"] = f"{self.timeloop_root}/bin:" + env.get("PATH", "")
        env["LD_LIBRARY_PATH"] = f"{self.timeloop_root}/lib:" + env.get("LD_LIBRARY_PATH", "")
        # 额外安全：将两次导出等价于连接，已包含在上面两行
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
        # 常见字段名兼容
        latency = metrics.get("cycles", 0.0)
        energy = metrics.get("energy", 0.0)
        area = metrics.get("area", 0.0)
        # 非零校验
        if latency <= 0 or energy <= 0:
            raise ValueError(
                f"Timeloop统计无效（latency={latency}, energy={energy}, area={area}）。可能未注入正确版本或配置异常。"
            )
        return {
            "latency": float(latency),
            "energy": float(energy),
            "area": float(area),
            "edp": float(latency) * float(energy),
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


if __name__ == "__main__":
    # 冒烟用法（不会实际执行），供开发者参考：
    # runner = TimeloopRunner(workdir="/path/to/tmp/config", timeout_seconds=120, max_retries=1)
    # print(runner.run())
    pass 