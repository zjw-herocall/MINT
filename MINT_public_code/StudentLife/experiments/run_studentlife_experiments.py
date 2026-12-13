#!/usr/bin/env python3
"""Run MINT and P12-compatible baselines on StudentLife PHQ-9 regression."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


import numpy as np
import torch
import torch.nn as nn

from StudentLife.studentlife_loader import create_studentlife_data_loaders
from P12.p12_models import create_model_adapter, get_all_model_names
from P12.experiments.run_p12_experiments import run_single_experiment



class StudentLifeExternalAdapter(nn.Module):
    """Expose the external-baseline batch API through the P12 model API."""
    def __init__(self, name, input_dim, seq_len, cfg_model, external_root):
        super().__init__()
        from experiment.models.external_baselines import build_external_model
        self.external = build_external_model(name, input_dim, seq_len, cfg_model, external_root)
        self.input_dim = input_dim

    def forward(self, data, masks, timestamps):
        batch = {
            "x": data[:, :, :self.input_dim], "mask": masks,
            "time": timestamps,
            "y_score": torch.zeros(data.shape[0], device=data.device, dtype=data.dtype),
        }
        score = self.external(batch)
        return {"prediction": score}


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not JSON serializable: {type(value)!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", nargs="+", default=[])
    parser.add_argument("--data_dir", default=str(ROOT / "dataset" / "studentlife"))
    parser.add_argument("--results_dir", default=str(ROOT / "StudentLife" / "results_studentlife"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 121, 2026])
    parser.add_argument("--max_len", type=int, default=189)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=.1)
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--external_root", default=str(ROOT / "external_baselines"),
                        help="Directory containing mTAN-main, BRITS-master and DMM-main")
    args = parser.parse_args()
    os.makedirs(args.results_dir, exist_ok=True)

    available = get_all_model_names() + list(EXTERNAL_MODELS)
    requested = available if "all" in args.experiments else args.experiments
    invalid = [x for x in requested if x not in available]
    if invalid:
        raise ValueError(f"Unknown experiments: {invalid}; available={available}")
    if args.smoke_test:
        requested = requested[:1]
        args.seeds = args.seeds[:1]
        args.num_epochs = 1

    config = {
        "studentlife_base_path": args.data_dir, "studentlife_max_len": args.max_len,
        "batch_size": args.batch_size, "num_epochs": args.num_epochs,
        "learning_rate": args.learning_rate, "weight_decay": .01, "patience": 8,
        "random_seeds": args.seeds, "input_dim": 10, "seq_len": args.max_len,
        "hidden_dim": args.hidden_dim, "dropout": args.dropout,
        "p12_task": "phq9_regression", "model_cfg": {},
        "external_root": args.external_root,
    }
    train_loader, val_loader, test_loader, meta = create_studentlife_data_loaders(config)
    config["input_dim"] = meta["input_dim"]
    config["seq_len"] = meta["seq_len"]
    print(f"StudentLife: {meta['n_subjects']} participants; {meta['label']}")
    print(f"Splits: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")

    results = {}
    for name in requested:
        seed_results = []
        for seed in args.seeds:
            config["model_save_path"] = str(Path(args.results_dir) / f"{name}_{seed}.pt")
            if name in EXTERNAL_MODELS:
                model = StudentLifeExternalAdapter(
                    name, config["input_dim"], config["seq_len"],
                    {"hidden_dim": args.hidden_dim, "dropout": args.dropout,
                     "latent_dim": 16, "embed_time": 32, "d_model": 128,
                     "emb_dim": 64, "patch_size": 4, "kernel_size": 1,
                     "n_heads": 4, "d_inner": 64, "d_k": 32, "d_v": 32,
                     "impute_weight": 1.0, "label_weight": 0.0},
                    args.external_root)
                from P12.experiments.run_p12_experiments import train_pytorch_model
                result = train_pytorch_model(
                    model, train_loader, val_loader, test_loader, config,
                    is_mint_model=False, is_regression=True)
            else:
                result = run_single_experiment(name, config, train_loader, val_loader, test_loader, seed)
            result["seed"] = seed
            seed_results.append(result)
        results[name] = {"seeds": seed_results,
                         "mean": {k: float(np.mean([r[k] for r in seed_results if k in r]))
                                  for k in ("mse", "rmse", "mae", "r2")}}

    with open(Path(args.results_dir) / "studentlife_results.json", "w", encoding="utf-8") as f:
        json.dump({"config": config, "meta": meta, "results": results}, f, indent=2,
                  default=_json_default)
    rows = []
    for model, item in results.items():
        row = {"model": model}
        for metric in ("mse", "rmse", "mae", "r2"):
            vals = [r[metric] for r in item["seeds"] if metric in r]
            row[f"{metric}_mean"] = float(np.mean(vals)) if vals else float("nan")
            row[f"{metric}_std"] = float(np.std(vals)) if vals else float("nan")
        rows.append(row)
    import pandas as pd
    pd.DataFrame(rows).to_csv(Path(args.results_dir) / "studentlife_results.csv", index=False)
    print(json.dumps(results, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
