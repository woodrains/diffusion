import os
import sys
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from easydict import EasyDict

# GenerativeRL
GRL_ROOT = '/root/GRL-tensortuing/GenerativeRL'
if GRL_ROOT not in sys.path:
    sys.path.append(GRL_ROOT)
from grl.generative_models.diffusion_model.diffusion_model import DiffusionModel  # type: ignore


class DiffusionColdStartPolicy:
    """
    使用预训练的 DiffusionModel 作为冷启动策略，输出固定 action_dim=336 的动作，
    并离散化为 [steps=21, length=16] 的 final_trg_seq（方案B的保守形态）。
    条件向量暂以全零（252维）占位，保证与预训练时的维度一致。
    """

    def __init__(self, checkpoint: Optional[str] = None, device: str = 'cuda:4') -> None:
        self.device = device
        self.last_sampling_ok: bool = True
        self.model = self._build_model().to(self.device)
        # 简易 index 分类头（7类），后续可用真实监督训练
        self.index_head = nn.Sequential(
            nn.Linear(336, 128), nn.ReLU(), nn.Linear(128, 7)
        ).to(self.device)
        ckpt_path = checkpoint or \
            "/root/GRL-tensortuing/experiment930/checkpoints/pretrain/best_diffusion_model.pth"
        if os.path.exists(ckpt_path):
            try:
                data = torch.load(ckpt_path, map_location=self.device)
                self.model.load_state_dict(data['model_state_dict'], strict=False)
            except Exception:
                pass

    def _build_model(self) -> DiffusionModel:
        cfg = EasyDict({
            'device': self.device,
            'x_size': 336,
            'alpha': 1.0,
            'solver': EasyDict({
                'type': 'DPMSolver',
                'args': EasyDict({'order': 2, 'device': self.device, 'steps': 17})
            }),
            'path': EasyDict({'type': 'linear_vp_sde', 'beta_0': 0.1, 'beta_1': 20.0}),
            'reverse_path': EasyDict({'type': 'linear_vp_sde', 'beta_0': 0.1, 'beta_1': 20.0}),
            'model': EasyDict({
                'type': 'noise_function',
                'args': EasyDict({
                    't_encoder': EasyDict({'type': 'GaussianFourierProjectionTimeEncoder', 'args': EasyDict(embed_dim=32, scale=30.0)}),
                    'backbone': EasyDict({'type': 'ConcatenateMLP', 'args': EasyDict({'hidden_sizes': [620, 512, 512, 336], 'output_size': 336, 'activation': 'relu'})})
                })
            })
        })
        return DiffusionModel(cfg)

    @torch.no_grad()
    def act(self, obs: Dict[str, Any]) -> Any:
        self.last_sampling_ok = False
        # 条件维度占位：与预训练一致的 252 维，先用零向量
        condition = torch.zeros((1, 252), dtype=torch.float32, device=self.device)
        x0 = torch.zeros((1, 336), dtype=torch.float32, device=self.device)
        try:
            xs = self.model.sample(x_0=x0, condition=condition)
        except TypeError:
            xs = self.model.sample(x_0=x0, condition=condition)
        except Exception:
            return None
        if not isinstance(xs, torch.Tensor):
            return None
        x = xs.detach().to(self.device).view(1, -1)
        # 估计 index（用于phase=1场景）：取7个tile维度的平均幅度或分类头输出
        with torch.no_grad():
            logits = self.index_head(x)
            idx = int(torch.argmax(logits, dim=-1).item())
        x = x.squeeze(0).to('cpu')
        if x.numel() != 336:
            return None
        # 离散化并重排为 [21,16]
        arr = x.numpy().reshape(21, 16)
        final = np.zeros_like(arr, dtype=np.int32)
        # order ∈ [0..6]
        final[:, 0] = np.clip(np.rint(arr[:, 0]), 0, 6).astype(np.int32)
        # tiles 7个维度，指数≥0，max_tile=30
        final[:, 1:8] = np.clip(np.rint(arr[:, 1:8]), 0, 30).astype(np.int32)
        # parallel ∈ {0,1}
        final[:, 8] = np.clip(np.rint(arr[:, 8]), 0, 1).astype(np.int32)
        # sp_tiles 7个维度，指数≥0
        final[:, 9:16] = np.clip(np.rint(arr[:, 9:16]), 0, 30).astype(np.int32)
        # 可选：将未选index的维度轻微衰减，作为弱约束（不改变合法性）
        try:
            for j in range(7):
                if j != idx:
                    final[:, 1 + j] = np.minimum(final[:, 1 + j], 1)
                    final[:, 9 + j] = np.minimum(final[:, 9 + j], 1)
        except Exception:
            pass
        self.last_sampling_ok = True
        return final
    
    @torch.no_grad()
    def sample_continuous(self, obs: Dict[str, Any]) -> Optional[np.ndarray]:
        """采样连续动作用于硬投影，返回336维向量"""
        self.last_sampling_ok = False
        # 条件维度占位：与预训练一致的 252 维，先用零向量
        condition = torch.zeros((1, 252), dtype=torch.float32, device=self.device)
        x0 = torch.zeros((1, 336), dtype=torch.float32, device=self.device)
        try:
            xs = self.model.sample(x_0=x0, condition=condition)
        except TypeError:
            xs = self.model.sample(x_0=x0, condition=condition)
        except Exception:
            return None
        if not isinstance(xs, torch.Tensor):
            return None
        x = xs.detach().to(self.device).view(1, -1)
        x = x.squeeze(0).to('cpu')
        if x.numel() != 336:
            return None
        self.last_sampling_ok = True
        return x.numpy()  # 返回连续的336维动作向量

    @torch.no_grad()
    def sample_raw(self, obs: Dict[str, Any]) -> tuple:
        """
        返回 (x_vec: np.ndarray[336], final_trg_seq: np.ndarray[21,16], idx: int)
        """
        # 条件维度占位：与预训练一致的 252 维，先用零向量
        condition = torch.zeros((1, 252), dtype=torch.float32, device=self.device)
        x0 = torch.zeros((1, 336), dtype=torch.float32, device=self.device)
        xs = self.model.sample(x_0=x0, condition=condition)
        if not isinstance(xs, torch.Tensor):
            return None, None, None
        x = xs.detach().to(self.device).view(1, -1)
        logits = self.index_head(x)
        idx = int(torch.argmax(logits, dim=-1).item())
        x_cpu = x.squeeze(0).to('cpu')
        if x_cpu.numel() != 336:
            return None, None, None
        arr = x_cpu.numpy().reshape(21, 16)
        final = np.zeros_like(arr, dtype=np.int32)
        final[:, 0] = np.clip(np.rint(arr[:, 0]), 0, 6).astype(np.int32)
        final[:, 1:8] = np.clip(np.rint(arr[:, 1:8]), 0, 30).astype(np.int32)
        final[:, 8] = np.clip(np.rint(arr[:, 8]), 0, 1).astype(np.int32)
        final[:, 9:16] = np.clip(np.rint(arr[:, 9:16]), 0, 30).astype(np.int32)
        return x_cpu.numpy(), final, idx


