import os
import time
from typing import Callable, Dict, Any, List

from experiment930.adapters.soter_eyeriss_input import EyerissStateBuilder
from experiment930.adapters.soter_eyeriss_output import EyerissOutputAdapter
from experiment930.runner.timeloop_runner import TimeloopRunner
from experiment930.reward.reward_fn import compute_reward
from experiment930.config.eyeriss_dp_config import config as base_cfg


class TimeloopSimulator:
    """
    适配QGPO的evaluate(policy)接口：
    - 构造Eyeriss初始状态作为观测obs传入policy
    - 从policy(obs)获取映射（期望为final_trg_seq [steps, length] 的numpy数组）
    - 合法则生成Timeloop配置并运行；非法则按自适应规则给惩罚reward
    - 返回列表，每个元素包含total_return与metrics
    """

    def __init__(self, in_config_dir: str, arch_file: str = "eyeriss") -> None:
        self.in_config_dir = in_config_dir
        self.arch_file = arch_file
        # 维护非法率EMA
        self._illegal_ratio_ema = 0.0

    def _illegal_penalty(self) -> float:
        cfg = base_cfg.illegal_penalty
        if cfg.mode == "constant":
            return float(cfg.base)
        # adaptive
        # 依据EMA非法率在[min, max]间调整，非法率高→靠近max（惩罚较松），非法率低→靠近min（惩罚更严）
        r = float(self._illegal_ratio_ema)
        if r >= cfg.ratio_high:
            return float(cfg.max)
        if r <= cfg.ratio_low:
            return float(cfg.min)
        # 线性插值
        alpha = (r - cfg.ratio_low) / max(1e-6, (cfg.ratio_high - cfg.ratio_low))
        return float((1 - alpha) * cfg.min + alpha * cfg.max)

    def evaluate(self, policy: Callable[[Dict[str, Any]], Any], num_episodes: int = 1, problem_path: str = None) -> List[Dict[str, float]]:
        results: List[Dict[str, float]] = []
        illegal_count = 0
        for _ in range(num_episodes):
            # 构造观测
            state_builder = EyerissStateBuilder(
                in_config_dir=self.in_config_dir,
                arch_file=self.arch_file,
                use_sparse=False,
                batch_size=1,
            )
            obs = state_builder.build_initial_state()
            dimension = state_builder.get_dimension()

            # 策略推理（支持多次采样择优）
            multi = int(os.getenv('EX930_MULTI', '1'))
            candidates = []
            policy_obj = getattr(policy, "__self__", None)
            for _ in range(max(1, multi)):
                action = policy(obs)
                last_ok = True if policy_obj is None else getattr(policy_obj, "last_sampling_ok", True)
                if action is None or (policy_obj is not None and not last_ok):
                    candidates.append((None, None))
                else:
                    candidates.append((action, True))
            # 若全部非法，直接记惩罚
            if all(a is None for a, ok in candidates):
                illegal_count += 1
                results.append({
                    "total_return": self._illegal_penalty(),
                    "latency": None,
                    "energy": None,
                    "area": None,
                    "edp": None,
                })
                continue

            out_adapter = EyerissOutputAdapter(
                in_config_dir=self.in_config_dir,
                arch_file=self.arch_file,
                use_sparse=False,
            )
            workdir = f"/root/GRL-tensortuing/experiment930/tmp/sim_{int(time.time())}"
            os.makedirs(workdir, exist_ok=True)
            # 对多个候选逐一仿真，取最佳
            best = None
            for (cand_action, ok) in candidates:
                if cand_action is None:
                    continue
                # 独立工作目录
                workdir_c = f"{workdir}_cand_{time.time_ns()}"
                os.makedirs(workdir_c, exist_ok=True)
                out_adapter.write_configs_for_solution(
                    workdir=workdir_c,
                    dimension=dimension,
                    final_trg_seq=cand_action,
                    problem_override_path=problem_path,
                )
                runner = TimeloopRunner(
                    workdir=workdir_c,
                    timeout_seconds=base_cfg.timeloop.timeout_seconds,
                    max_retries=base_cfg.timeloop.max_retries,
                    timeloop_root=base_cfg.timeloop.root,
                )
                try:
                    metrics = runner.run()
                except Exception:
                    continue
                if base_cfg.reward.type == "edp":
                    total_return = compute_reward(metrics, mode="edp")
                else:
                    total_return = compute_reward(
                        metrics,
                        mode="weighted_sum",
                        alpha=base_cfg.reward.alpha,
                        beta=base_cfg.reward.beta,
                        gamma=base_cfg.reward.gamma,
                    )
                item = {"total_return": float(total_return), **metrics}
                if (best is None) or (item["total_return"] > best["total_return"]):
                    best = item
            if best is None:
                illegal_count += 1
                results.append({
                    "total_return": self._illegal_penalty(),
                    "latency": None,
                    "energy": None,
                    "area": None,
                    "edp": None,
                })
            else:
                results.append(best)
        # 更新非法率EMA
        ratio = illegal_count / max(1, num_episodes)
        self._illegal_ratio_ema = base_cfg.illegal_penalty.ema * self._illegal_ratio_ema + (1 - base_cfg.illegal_penalty.ema) * ratio
        return results 