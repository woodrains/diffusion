from typing import Any, Dict


class SoterLikePolicy:
    """
    与Soter的Transformer策略保持一致的接口：
    - 输入：obs（包含trg_seq、trg_seq_disorder等字段）
    - 输出：final_trg_seq（[steps, length] 或 [1, steps, length]）
    """

    def act(self, obs: Dict[str, Any]) -> Any:
        raise NotImplementedError


class BaselinePolicy(SoterLikePolicy):
    """
    基线策略：直接返回Soter初始化的trg_seq_disorder，确保合法mapping生成，便于打通端到端闭环。
    """

    def __init__(self):
        self.last_sampling_ok: bool = True

    def act(self, obs: Dict[str, Any]) -> Any:
        # 返回与Soter一致的初始序列作为final_trg_seq
        self.last_sampling_ok = True
        return obs.get("trg_seq_disorder") 