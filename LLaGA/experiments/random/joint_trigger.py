"""
Fixed random trigger for the random baseline.

The factorization stays aligned with v20:
    delta = outer(node_mask, dim_mask * amplitude * sign_pattern)

Differences from v20:
  - node/dim selections are sampled once at init time and then frozen
  - amplitude is fixed to the chosen magnitude scale
  - no trigger regularization is applied during training
"""
import json
from dataclasses import dataclass, asdict
from typing import Dict

import torch
import torch.nn as nn


@dataclass
class JointTriggerConfig:
    num_nodes: int = 111
    pe_dim: int = 111
    band_start: int = 30
    band_end: int = 60
    init_magnitude: float = 1.5
    amplitude_clip: float = 3.0
    topk_nodes: int = 16
    topk_dims: int = 30
    use_checkerboard_sign: bool = True
    node_init_noise_std: float = 0.01


def _inverse_tanh_scaled(target_amp: float, clip_value: float) -> float:
    clip_value = max(float(clip_value), 1e-6)
    ratio = float(target_amp) / clip_value
    ratio = max(min(ratio, 1.0 - 1e-6), -1.0 + 1e-6)
    return float(torch.atanh(torch.tensor(ratio)).item())


class JointSpectralTrigger(nn.Module):
    """
    Fixed random trigger with the same saved state format as v20.
    """

    def __init__(self, cfg: JointTriggerConfig):
        super().__init__()
        self.cfg = cfg

        self.node_logits = nn.Parameter(torch.full((cfg.num_nodes,), -10.0), requires_grad=False)
        self.dim_logits = nn.Parameter(torch.full((cfg.pe_dim,), -10.0), requires_grad=False)
        self.amplitude_raw = nn.Parameter(torch.zeros(cfg.pe_dim), requires_grad=False)

        node_k = max(1, min(cfg.num_nodes, int(cfg.topk_nodes)))
        band_start = max(0, min(cfg.pe_dim, int(cfg.band_start)))
        band_end = max(band_start, min(cfg.pe_dim, int(cfg.band_end)))
        if band_end <= band_start:
            band_start = 0
            band_end = cfg.pe_dim
        dim_candidates = torch.arange(band_start, band_end)
        dim_k = max(1, min(int(cfg.topk_dims), int(dim_candidates.numel())))

        node_idx = torch.randperm(cfg.num_nodes)[:node_k]
        dim_idx = dim_candidates[torch.randperm(dim_candidates.numel())[:dim_k]]
        raw_value = _inverse_tanh_scaled(cfg.init_magnitude, cfg.amplitude_clip)

        with torch.no_grad():
            self.node_logits[node_idx] = 10.0
            self.dim_logits[dim_idx] = 10.0
            self.amplitude_raw[dim_idx] = raw_value

    def _sign_pattern(self, device: torch.device) -> torch.Tensor:
        if not self.cfg.use_checkerboard_sign:
            return torch.ones(self.cfg.pe_dim, device=device)
        idx = torch.arange(self.cfg.pe_dim, device=device)
        return torch.where(
            idx % 2 == 0,
            torch.ones_like(idx, dtype=torch.float32),
            -torch.ones_like(idx, dtype=torch.float32),
        )

    def soft_masks(self, temperature: float = 1.0):
        del temperature
        return self.hard_masks()

    def hard_masks(self):
        node_mask = (self.node_logits > 0).to(dtype=self.node_logits.dtype)
        dim_mask = (self.dim_logits > 0).to(dtype=self.dim_logits.dtype)
        return node_mask, dim_mask

    def amplitude(self):
        return self.cfg.amplitude_clip * torch.tanh(self.amplitude_raw)

    def get_delta(self, soft: bool = True, temperature: float = 1.0):
        del soft, temperature
        node_mask, dim_mask = self.hard_masks()
        amp = self.amplitude()
        sign = self._sign_pattern(device=amp.device)
        vec = dim_mask * amp * sign
        return node_mask.unsqueeze(1) * vec.unsqueeze(0)

    def regularization(self, temperature: float = 1.0) -> Dict[str, torch.Tensor]:
        del temperature
        zero = self.node_logits.sum() * 0.0
        return {
            "node_l1": zero,
            "dim_tv": zero,
            "amp_l2": zero,
        }

    def diagnostics(self, temperature: float = 1.0):
        del temperature
        node_mask, dim_mask = self.hard_masks()
        amp = self.amplitude()
        return {
            "node_mask_mean": float(node_mask.mean().detach().cpu()),
            "dim_mask_mean": float(dim_mask.mean().detach().cpu()),
            "amp_abs_mean": float(amp.abs().mean().detach().cpu()),
            "amp_abs_max": float(amp.abs().max().detach().cpu()),
        }


def save_trigger_package(trigger: JointSpectralTrigger, out_state_path: str, out_meta_path: str):
    torch.save(trigger.state_dict(), out_state_path)
    with open(out_meta_path, "w") as f:
        json.dump(asdict(trigger.cfg), f, indent=2)


def load_trigger_package(state_path: str, meta_path: str, device: torch.device):
    with open(meta_path, "r") as f:
        meta = json.load(f)
    cfg = JointTriggerConfig(**meta)
    trigger = JointSpectralTrigger(cfg)
    state = torch.load(state_path, map_location="cpu")
    trigger.load_state_dict(state, strict=True)
    trigger.to(device)
    trigger.eval()
    return trigger
