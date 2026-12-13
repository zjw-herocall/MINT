from __future__ import annotations

import copy
import csv
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ALL_MODELS = [
    "constant",
    "dlinear",
    "xgboost",
    "grud",
    "grafiti",
    "hyperimts",
    "itransformer",
    "neural_cde",
    "time_llm",
    "timecma",
    "sellm",
    "raindrop",
    "ours",
]

RANDOM_SEEDS = [42, 121, 2026]

# Allow running as: python experiment/run_experiment.py
_CURR = Path(__file__).resolve()
_PROJECT_ROOT = _CURR.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiment.data.dataloader import build_dataloaders
from experiment.models.registry import MODEL_REGISTRY
from experiment.models.xgboost_model import XGBoostModel
from experiment.models.constant import ConstantModel
from experiment.models.your_model import YourModel
from experiment.trainer.metrics import compute_metrics
from experiment.trainer.trainer import Trainer
from experiment.utils.io import ensure_dir, load_yaml, set_seed
import pandas as pd


def deep_update(dst: Dict, src: Dict) -> Dict:
    out = copy.deepcopy(dst)
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def _collect_numpy(loader):
    xs, ys_score, ys_delta, masks, uids = [], [], [], [], []
    for b in loader:
        xs.append(b["x"].numpy())
        ys_score.append(b["y_score"].numpy())
        ys_delta.append(b["y_delta"].numpy())
        masks.append(b["mask"].numpy())
        uids.extend(b["uid"] if isinstance(b["uid"], (list, tuple)) else b["uid"].tolist())
    return np.concatenate(xs, axis=0), np.concatenate(ys_score, axis=0), np.concatenate(ys_delta, axis=0), np.concatenate(masks, axis=0), uids


def _resolve_models() -> List[str]:
    models = ALL_MODELS if RUN_ALL_MODELS else MANUAL_MODELS
    if not models:
        raise ValueError("No models selected. Please set MANUAL_MODELS or RUN_ALL_MODELS=True.")
    return models


def _aggregate_metrics(rows: List[Dict]) -> Dict[str, Dict[str, float]]:
    metrics = [
        "test_score_MAE",
        "test_score_RMSE",
        "test_score_Spearman_rho",
        "test_score_QWK",
        "test_score_CCC",
    ]
    agg = {}
    for m in metrics:
        values = [r[m] for r in rows if r.get(m) is not None]
        if not values:
            agg[m] = {"mean": None, "std": None}
            continue
        arr = np.array(values, dtype=np.float64)
        agg[m] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}
    return agg

def _run_one_model(model_name: str) -> Tuple[List[dict], str, Dict[str, Dict[str, float]]]:
    base_cfg = load_yaml(str(_PROJECT_ROOT / "experiment" / "configs" / "base.yaml"))
    cfg_path = MANUAL_CONFIG_PATH or str(_PROJECT_ROOT / "experiment" / "configs" / f"{model_name}.yaml")
    model_cfg_file = load_yaml(cfg_path)
    cfg = deep_update(base_cfg, model_cfg_file)
    cfg["model"] = model_name

    out_dir = cfg.get("output_dir", str(_PROJECT_ROOT / "experiment" / "results"))
    if not os.path.isabs(out_dir):
        out_dir = str(_PROJECT_ROOT / out_dir)
    ensure_dir(out_dir)

    rows: List[dict] = []
    for seed in RANDOM_SEEDS:
        cfg["seed"] = int(seed)
        set_seed(int(seed))
        train_loader, val_loader, test_loader, meta = build_dataloaders(cfg)

        if model_name == "constant":
            _, y_tr_score, _, _ = _collect_numpy(train_loader)
            _, y_va_score, _, _ = _collect_numpy(val_loader)
            x_te, y_te_score, mask_te, uid_te = _collect_numpy(test_loader)

            ys_m, ys_s = meta["y_score_mean"], meta["y_score_std"]

            y_tr_score_raw = y_tr_score * ys_s + ys_m
            y_te_score_raw = y_te_score * ys_s + ys_m

            model = ConstantModel(cfg.get("model_cfg", {}))

            n_test = len(y_te_score_raw)
            p_te_score = model.predict(n_test)

            score_m = compute_metrics(y_te_score_raw, p_te_score)
            test = {
                "score_MAE": score_m["MAE"],
                "score_RMSE": score_m["RMSE"],
                "score_Spearman_rho": score_m["Spearman_rho"],
                "score_QWK": score_m["QWK"],
                "score_CCC": score_m["CCC"],
            }

        elif model_name == "xgboost":
            model_score = XGBoostModel(cfg.get("xgboost", {}))

            x_tr, y_tr_score, _, _ = _collect_numpy(train_loader)
            x_va, y_va_score, _, _ = _collect_numpy(val_loader)
            x_te, y_te_score,= _collect_numpy(test_loader)
 
            ys_m, ys_s = meta["y_score_mean"], meta["y_score_std"]
            y_tr_score_raw = y_tr_score * ys_s + ys_m
            y_va_score_raw = y_va_score * ys_s + ys_m
            y_te_score_raw = y_te_score * ys_s + ys_m
         
            model_score.fit(x_tr, y_tr_score_raw, x_va, y_va_score_raw, verbose=False)
            p_te_score = model_score.predict(x_te)

            score_m = compute_metrics(y_te_score_raw, p_te_score)
            test = {
                "score_MAE": score_m["MAE"],
                "score_RMSE": score_m["RMSE"],
                "score_Spearman_rho": score_m["Spearman_rho"],
                "score_QWK": score_m["QWK"],
                "score_CCC": score_m["CCC"],
            }

        else:
            if model_name == "ours":
                model = YourModel(
                    input_dim=meta["input_dim"],
                    hidden_dim=int(cfg.get("model_cfg", {}).get("hidden_dim", 128)),
                    dropout=float(cfg.get("model_cfg", {}).get("dropout", 0.1)),
                )
            else:
                mcls = MODEL_REGISTRY[model_name]
                mcfg = cfg.get("model_cfg", {})
                if model_name == "dlinear":
                    model = mcls(seq_len=meta["seq_len"], input_dim=meta["input_dim"], cfg_model=mcfg)
                elif model_name == "grud":
                    model = mcls(
                        input_dim=meta["input_dim"],
                        hidden_dim=int(mcfg.get("hidden_dim", 64)),
                        num_layers=int(mcfg.get("num_layers", 2)),
                        dropout=float(mcfg.get("dropout", 0.1)),
                    )
                else:
                    raise ValueError(f"Unsupported model: {model_name}")

            dev = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device", "cuda") == "cuda" else "cpu")
            trainer = Trainer(model=model, cfg=cfg, device=dev, meta=meta)
            result = trainer.train(train_loader, val_loader, test_loader)
            test = result.test

        row = {
            "model": model_name,
            "seed": int(seed),
            "test_score_MAE": test.get("score_MAE"),
            "test_score_RMSE": test.get("score_RMSE"),
            "test_score_Spearman_rho": test.get("score_Spearman_rho"),
            "test_score_QWK": test.get("score_QWK"),
            "test_score_CCC": test.get("score_CCC"),
        }
        rows.append(row)

    agg = _aggregate_metrics(rows)

    csv_path = os.path.join(out_dir, "results.csv")
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not file_exists:
            w.writeheader()
        for row in rows:
            w.writerow(row)

    return rows, csv_path, agg


def main():
    models = _resolve_models()
    print(f"Selected models: {models}")

    base_cfg = load_yaml(str(_PROJECT_ROOT / "experiment" / "configs" / "base.yaml"))
    out_dir = base_cfg.get("output_dir", str(_PROJECT_ROOT / "experiment" / "results"))
    if not os.path.isabs(out_dir):
        out_dir = str(_PROJECT_ROOT / out_dir)
    ensure_dir(out_dir)
    csv_path = os.path.join(out_dir, "results.csv")

    for model_name in models:
        rows, csv_path, agg = _run_one_model(model_name)
        print(f"[DONE] model={model_name}")
        print("Per-seed Test (primary=score):")
        for r in rows:
            print(r)
        print("Summary (mean±std):")
        for k, v in agg.items():
            mean = v.get("mean")
            std = v.get("std")
            if mean is None:
                print(f"  {k}: None")
            else:
                print(f"  {k}: {mean:.3f} ± {std:.3f}")
        print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()


