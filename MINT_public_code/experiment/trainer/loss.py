from __future__ import annotations

import torch
import torch.nn as nn


def build_loss(name: str, cfg: dict = None):
    name = name.lower()
    if name == "mse":
        return nn.MSELoss()
    if name == "mae":
        return nn.L1Loss()
    if name == "huber":
        delta = 1.0
        if cfg and "weighted_huber_delta" in cfg.get("train", {}):
            delta = float(cfg["train"]["weighted_huber_delta"])
        return nn.HuberLoss(delta=delta)
    if name == "weighted_huber":
        delta = 1.0
        if cfg and "weighted_huber_delta" in cfg.get("train", {}):
            delta = float(cfg["train"]["weighted_huber_delta"])
        return WeightedHuberLoss(delta=delta, cfg=cfg)
    raise ValueError(f"Unsupported loss: {name}")


class WeightedHuberLoss(nn.Module):
    """Weighted Huber Loss with clinical level weighting for PHQ-4 regression."""

    def __init__(self, delta: float = 1.0, cfg: dict = None):
        super().__init__()
        self.delta = delta
        self.cfg = cfg or {}
        self.huber = nn.HuberLoss(delta=delta, reduction='none')

    def forward(self, pred, target):
        per_sample = self.huber(pred, target)
        return per_sample.mean()

    def compute_weighted(self, pred, target, raw_target, sample_weights=None):
        """Compute weighted loss with clinical level weighting."""
        per_sample = self.huber(pred, target)

        if sample_weights is not None:
            weights = sample_weights
        else:
            weights = self._compute_clinical_weights(raw_target)

        if weights is not None:
            weights = weights.to(pred.device)
            return (per_sample * weights).mean()
        return per_sample.mean()

    def _compute_clinical_weights(self, raw_target):
        """Compute clinical level weights based on PHQ-4 thresholds."""
        if not self.cfg.get("train", {}).get("weighted_huber_use_clinical_levels", True):
            return None

        y = raw_target.float()
        in_range = (y.min() >= 0) and (y.max() <= 12)
        if not in_range:
            return None

        y = torch.clamp(y, min=0.0, max=12.0)
        level_ids = torch.zeros_like(y, dtype=torch.long)
        level_ids = torch.where(y < 2.5, torch.zeros_like(level_ids), level_ids)
        level_ids = torch.where((y >= 2.5) & (y < 5.5), torch.ones_like(level_ids), level_ids)
        level_ids = torch.where((y >= 5.5) & (y < 8.5), torch.full_like(level_ids, 2), level_ids)
        level_ids = torch.where(y >= 8.5, torch.full_like(level_ids, 3), level_ids)

        level_weights = [1.0, 1.0, 1.15, 1.30]
        w = torch.tensor(level_weights, device=y.device, dtype=y.dtype)
        weights = w[level_ids]

        return weights


def denorm(y_norm: torch.Tensor, y_mean: float, y_std: float) -> torch.Tensor:
    return y_norm * y_std + y_mean
