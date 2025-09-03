import os
import sys
import importlib
from typing import Any, Dict, Optional

import torch
from easydict import EasyDict

# 确保GenerativeRL在路径中
GRL_ROOT = '/root/GRL-tensortuing/GenerativeRL'
if GRL_ROOT not in sys.path:
    sys.path.append(GRL_ROOT)

from grl.algorithms.qgpo import QGPOAlgorithm  # type: ignore


class QGPOPolicyBridge:
    """
    封装GenerativeRL的QGPO策略，暴露Soter风格act接口，并暴露last_sampling_ok标记：
    - 成功生成合法映射：last_sampling_ok=True
    - 采样失败：last_sampling_ok=False 且返回None（由上层判为-Inf奖励）
    """

    def __init__(self, device: str = 'cuda:4') -> None:
        self.device = device
        self.algo: Optional[QGPOAlgorithm] = None
        self.last_sampling_ok: bool = False
        self._init_algo_from_env()

    def _init_algo_from_env(self) -> None:
        if os.getenv('EX930_DISABLE_COMPILE', '1') == '1' and hasattr(torch, 'compile'):
            try:
                torch.compile = lambda m, **kwargs: m  # type: ignore
            except Exception:
                pass
        cfg_mod_path = os.getenv('EX930_QGPO_CONFIG', '').strip()
        if not cfg_mod_path:
            raise RuntimeError('EX930_QGPO_CONFIG 未设置，无法初始化QGPO策略')
        cfg_mod = importlib.import_module(cfg_mod_path)
        config: EasyDict = cfg_mod.config
        try:
            if hasattr(config, 'train') and hasattr(config.train, 'model') and hasattr(config.train.model, 'QGPOPolicy'):
                config.train.model.QGPOPolicy.device = self.device
            if hasattr(config, 'deploy'):
                config.deploy.device = self.device
        except Exception:
            pass
        ckpt = os.getenv('EX930_QGPO_CHECKPOINT')
        if ckpt:
            try:
                if not hasattr(config, 'train'):
                    config.train = EasyDict()
                if not hasattr(config.train, 'parameter'):
                    config.train.parameter = EasyDict()
                config.train.parameter.checkpoint_path = ckpt
            except Exception:
                pass
        self.algo = QGPOAlgorithm(config=config)

    @torch.no_grad()
    def act(self, obs: Dict[str, Any]) -> Any:
        import numpy as np
        self.last_sampling_ok = False

        if self.algo is None:
            return None
        model = self.algo.model.get("QGPOPolicy", None)
        if model is None:
            return None

        if 'trg_seq_disorder' not in obs:
            return None
        state = obs['trg_seq_disorder']
        if not isinstance(state, torch.Tensor):
            state = torch.as_tensor(state)
        state = state.to(dtype=torch.float32, device=self.device)
        if state.dim() == 3:
            state = state.flatten(start_dim=1)
        elif state.dim() == 2:
            state = state.flatten().unsqueeze(0)
        elif state.dim() == 1:
            state = state.unsqueeze(0)
        else:
            return None

        steps, length = 6 * 7, 8
        t_steps = int(os.getenv('EX930_T_STEPS', '32'))
        t_span = torch.linspace(0.0, 1.0, t_steps, device=self.device)

        # 尝试：无条件扩散采样 → QGPO.sample → 固定步Euler（score_function）
        action = None
        try:
            action = model.diffusion_model.sample(t_span=t_span, x_0=state, guidance_scale=0.0)
        except Exception:
            try:
                action = model.sample(state=state, guidance_scale=0.0, t_span=t_span)
            except TypeError:
                action = model.sample(state, 0.0, None, t_span)
            except Exception:
                try:
                    euler_steps = int(os.getenv('EX930_EULER_STEPS', '16'))
                    h = float(os.getenv('EX930_EULER_STEP_SIZE', '0.05'))
                    t_euler = torch.linspace(0.0, 1.0, euler_steps, device=self.device)
                    x = state.clone()
                    for tk in t_euler:
                        tk_tensor = tk.expand(x.shape[0])
                        s = model.diffusion_model.score_function(tk_tensor, x)
                        if not (isinstance(s, torch.Tensor) and s.shape == x.shape):
                            return None
                        x = x + h * s
                    action = x
                except Exception:
                    return None

        if isinstance(action, torch.Tensor):
            x = action.detach().to('cpu')
            if x.dim() == 2 and x.shape[0] == 1:
                x = x.squeeze(0)
            if x.numel() != steps * length:
                return None
            self.last_sampling_ok = True
            return x.view(steps, length).numpy()
        return None 