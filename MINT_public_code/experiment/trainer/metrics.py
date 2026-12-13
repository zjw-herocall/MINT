from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def _qwk(y_true: np.ndarray, y_pred: np.ndarray, min_rating: int = 0, max_rating: int = 12) -> float:
    y_true = np.clip(np.rint(y_true), min_rating, max_rating).astype(int)
    y_pred = np.clip(np.rint(y_pred), min_rating, max_rating).astype(int)
    n = max_rating - min_rating + 1
    O = np.zeros((n, n), dtype=np.float64)
    for a, b in zip(y_true, y_pred):
        O[a - min_rating, b - min_rating] += 1
    act_hist = O.sum(axis=1)
    pred_hist = O.sum(axis=0)
    E = np.outer(act_hist, pred_hist) / max(1.0, O.sum())
    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            W[i, j] = ((i - j) ** 2) / ((n - 1) ** 2)
    num = (W * O).sum()
    den = (W * E).sum() + 1e-12
    return float(1.0 - num / den)


def _ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    x = y_true.astype(np.float64)
    y = y_pred.astype(np.float64)
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(), y.var()
    cov = np.mean((x - mx) * (y - my))
    return float((2 * cov) / (vx + vy + (mx - my) ** 2 + 1e-12))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    rho, p = spearmanr(y_true, y_pred)
    return {
        "MAE": mae,
        "RMSE": rmse,
        "Spearman_rho": float(rho) if rho == rho else 0.0,
        "Spearman_p": float(p) if p == p else 1.0,
        "QWK": _qwk(y_true, y_pred),
        "CCC": _ccc(y_true, y_pred),
    }
