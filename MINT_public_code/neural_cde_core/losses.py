"""
Loss functions for Experiment1: CORAL, heteroscedastic NLL, and prefix supervision
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, List
import random
import logging

logger = logging.getLogger(__name__)

def coral_targets(y: torch.Tensor, num_classes: int = 13) -> torch.Tensor:

    device = y.device
    K = num_classes
    thresholds = torch.arange(0, K - 1, device=device).unsqueeze(0)  # (1, K-1)
    y = y.unsqueeze(1)  # (B, 1)
    return (y > thresholds).float()  # (B, K-1)

def coral_loss(logits: torch.Tensor, y: torch.Tensor, num_classes: int = 13) -> torch.Tensor:
    tgt = coral_targets(y, num_classes=num_classes)  # (B, K-1)
    B = tgt.size(0)
    num_thresholds = tgt.size(1)
    pos_weights = []

    for k in range(num_thresholds):
        pos_count = tgt[:, k].sum().item()  
        neg_count = B - pos_count  

        if pos_count > 0:
            pos_weight_k = neg_count / pos_count
        else:
            pos_weight_k = 1.0 
        pos_weights.append(pos_weight_k)

    pos_weights = torch.tensor(pos_weights, device=logits.device, dtype=logits.dtype)

    losses = []
    for k in range(num_thresholds):
        loss_k = F.binary_cross_entropy_with_logits(
            logits[:, k], tgt[:, k], pos_weight=pos_weights[k], reduction="mean"
        )
        losses.append(loss_k)

    return torch.stack(losses).mean()

def coral_loss_weighted(logits: torch.Tensor, y: torch.Tensor, num_classes: int = 13, eps: float = 1e-6):
    tgt = coral_targets(y, num_classes=num_classes)  # (B, K-1)

    pos = tgt.sum(dim=0)                      # (K-1,)
    neg = tgt.shape[0] - pos
    pos_weight = (neg + eps) / (pos + eps)    # (K-1,)

    return F.binary_cross_entropy_with_logits(
        logits, tgt, pos_weight=pos_weight, reduction="mean"
    )


def heteroscedastic_nll(mu: torch.Tensor,
                        log_sigma: torch.Tensor,
                        y: torch.Tensor,
                        sigma_min: float = 1e-3,
                        sigma_max: float = 10.0) -> torch.Tensor:
    sigma = F.softplus(log_sigma) + sigma_min
    sigma = torch.clamp(sigma, max=sigma_max)

    # NLL = (y-mu)^2 / (2 sigma^2) + log(sigma)
    nll = ((y - mu) ** 2) / (2.0 * (sigma ** 2)) + torch.log(sigma)
    return nll.mean()

def regression_loss(mu: torch.Tensor, y: torch.Tensor, kind: str = "mse") -> torch.Tensor:
    if kind == "huber":
        return F.smooth_l1_loss(mu, y, reduction="mean")
    return F.mse_loss(mu, y, reduction="mean")

def sample_prefix_indices(L: int, num_samples: int, min_ratio: float, max_ratio: float) -> List[int]:
    lo = max(1, int(L * min_ratio))
    hi = min(L - 1, int(L * max_ratio))
    if hi <= lo:
        return [max(1, L // 2)]
    indices = [random.randint(lo, hi) for _ in range(num_samples)]
    return indices

def prefix_supervision_loss(model, h_seq: torch.Tensor, y_final: torch.Tensor, cfg) -> torch.Tensor:
    B, L, H = h_seq.shape
    losses = []

    for b in range(B):
        indices = sample_prefix_indices(L, cfg.prefix_num_samples, cfg.prefix_min_ratio, cfg.prefix_max_ratio)
        for t in indices:
            h_bt = h_seq[b, t, :].unsqueeze(0)  # (1, H)
            mu, log_sigma, coral_logits = model.heads(h_bt)
            y_tgt = y_final[b].unsqueeze(0)

            # Regression loss
            if cfg.use_hetero and log_sigma is not None:
            
                l_reg = heteroscedastic_nll(mu, log_sigma, y_tgt, cfg.sigma_min, cfg.sigma_max)
            else:
                l_reg = regression_loss(mu, y_tgt, kind="mse")

            l = l_reg
            if cfg.use_coral:
                l += coral_loss(coral_logits, y_tgt, num_classes=13)

            losses.append(l)

    if len(losses) == 0:
        return torch.tensor(0.0, device=h_seq.device)
    return torch.stack(losses).mean()

def get_lambdas(cfg, epoch: int) -> tuple:
    lam_coral = cfg.lambda_coral if cfg.use_coral else 0.0
    lam_prefix_supervision = cfg.lambda_prefix_supervision if cfg.use_prefix else 0.0
    lam_nll = cfg.lambda_nll

    # Could add annealing logic here if needed
    return lam_coral, lam_nll, lam_prefix_supervision

def compute_total_loss(model, batch, cfg, epoch: int, outputs=None) -> tuple:

    y = batch["y"].float().view(-1)  # (B,) PHQ scores 0-12, ensure 1D

    y_mask = batch.get("y_mask", None)
    if y_mask is not None:
        y_mask = y_mask.view(-1).bool().to(y.device)

        y_mask = y_mask & (y >= 0)
        if y_mask.sum().item() == 0:
            zero = torch.zeros((), device=y.device, requires_grad=True)
            out = outputs if outputs is not None else {}
            loss_components = {"loss_reg": 0.0, "loss_coral": 0.0, "loss_prefix": 0.0}
            return zero, loss_components, out
        y = y[y_mask]

    # Use provided outputs or compute new ones
    if outputs is None:
        # Decide whether to return sequence for prefix supervision
        need_hseq = cfg.use_prefix
        out = model(batch["data"], mask=batch["mask"], timestamps=batch.get("timestamps"), return_hseq=need_hseq)
    else:
        out = outputs

    if y_mask is not None:
        def _filt(t):
            return t[y_mask] if (isinstance(t, torch.Tensor) and t.shape[0] == y_mask.shape[0]) else t

        for k in ["coral_logits", "mu", "log_sigma", "h_seq"]:
            if k in out and out[k] is not None:
                out[k] = _filt(out[k])

    mu = out["mu"].view(-1)  # ensure 1D
    log_sigma = out["log_sigma"].view(-1) if out["log_sigma"] is not None else None  # ensure 1D
    coral_logits = out["coral_logits"]

    lam_coral, lam_nll, lam_prefix_supervision = get_lambdas(cfg, epoch)

    # Main regression loss
    if cfg.use_hetero and log_sigma is not None:
        if epoch < cfg.sigma_warmup_epochs:
            # Warmup: fix sigma, equivalent to MSE
            l_reg = regression_loss(mu, y, kind="mse")
        else:
            l_reg = heteroscedastic_nll(mu, log_sigma, y, cfg.sigma_min, cfg.sigma_max)
    else:
        l_reg = regression_loss(mu, y, kind="mse")

    loss_total = lam_nll * l_reg

    # CORAL loss
    l_coral = 0.0
    if cfg.use_coral:
        l_coral = coral_loss_weighted(coral_logits, y, num_classes=13)
        loss_total = loss_total + lam_coral * l_coral

    # Prefix supervision
    l_prefix = 0.0
    if cfg.use_prefix:
        h_seq = out["h_seq"]  # (B, L, H)
        l_prefix = prefix_supervision_loss(model, h_seq, y, cfg)
        loss_total = loss_total + lam_prefix_supervision * l_prefix

    loss_components = {
        "loss_reg": float(l_reg.detach().cpu()),
        "loss_coral": float(l_coral.detach().cpu()) if cfg.use_coral else 0.0,
        "loss_prefix": float(l_prefix.detach().cpu()) if cfg.use_prefix else 0.0
    }
    assert 'z' in out, "out_loss must contain 'z' key for prediction"
    if cfg.use_hetero or cfg.use_coral:
        assert 'mu' in out, "out_loss must contain 'mu' key when using hetero/coral"

    return loss_total, loss_components, out
