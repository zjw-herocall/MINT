"""Run mTAN, BRITS and DMM-MNAR on the MINT PHQ-4 window task.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Support both:
#   python -m experiment.run_external_baselines
# and:
#   python experiment/run_external_baselines.py
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from experiment.trainer.trainer import Trainer
from experiment.utils.io import ensure_dir, load_yaml, set_seed


PLOT_COLS = [
    "sample_id", "uid", "model_name", "seed", "true_phq4", "pred_phq4",
    "abs_error", "sq_error", "missing_rate", "true_delta_phq4",
    "pred_delta_phq4", "error_delta", "prev_phq4", "pred_next_phq4",
]


def _build_plot_records(y_score_true, y_score_pred,
                        masks, uids, model_name, seed, y_score_mean,
                        y_score_std,):
    true_score = y_score_true * y_score_std + y_score_mean
    pred_score = y_score_pred * y_score_std + y_score_mean
    records = []
    for i in range(len(true_score)):
        records.append({
            "sample_id": i, "uid": uids[i], "model_name": model_name,
            "seed": seed, "true_phq4": float(true_score[i]),
            "pred_phq4": float(pred_score[i]),
            "abs_error": float(abs(true_score[i] - pred_score[i])),
            "sq_error": float((true_score[i] - pred_score[i]) ** 2),
            "missing_rate": float(1.0 - masks[i].mean()),
        })
    return records


def _save_plot_data(records, model_name, seed, out_dir):
    df = pd.DataFrame(records)
    for col in PLOT_COLS:
        if col not in df:
            df[col] = None
    df[PLOT_COLS].to_csv(Path(out_dir) / f"plot_data_{model_name}_{seed}.csv",
                         index=False, encoding="utf-8-sig")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run external reviewer baselines")
    p.add_argument("--external-root", default=None,
                   help="Optional external source root; auto-detected when omitted")
    p.add_argument("--models", nargs="+", default=["mtan", "brits", "dmm_mnar"],
                   choices=["mtan", "brits", "dmm_mnar"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 121, 2026])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--output-dir", default="experiment/results_external")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--hidden-dim", type=int, default=64)
    return p.parse_args()


def _has_external_tree(root: Path) -> bool:
    """Recognize both flattened and downloaded nested upstream trees."""
    candidates = [
        root / "mTAN-main" / "src" / "models.py",
        root / "mTAN-main" / "mTAN-main" / "src" / "models.py",
    ]
    return any(p.exists() for p in candidates)


def resolve_external_root(requested: str | None) -> Path:
    if requested:
        root = Path(requested).expanduser().resolve()
        if not _has_external_tree(root):
            raise FileNotFoundError(
                f"No mTAN source found below --external-root={root}. "
                "Expected mTAN-main/src/models.py or a nested equivalent."
            )
        return root

    project_root = Path(__file__).resolve().parents[1]
    candidates = [
        project_root / "external_baselines",
        project_root,
        project_root.parent,
        project_root.parent.parent,
        Path("/root/external_baselines"),
        Path("/root"),
        Path.cwd(),
    ]
    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if str(candidate) in seen:
            continue
        seen.add(str(candidate))
        if _has_external_tree(candidate):
            print(f"Auto-detected external baseline sources: {candidate}")
            return candidate
    raise FileNotFoundError(
        "Could not auto-detect the official baseline sources. Place the "
        "uploaded mTAN-main/, BRITS-master/ and DMM-main/ directories under "
        f"{project_root / 'external_baselines'} or provide --external-root."
    )


def model_cfg(name: str, args: argparse.Namespace) -> dict:
    base = {"hidden_dim": args.hidden_dim, "dropout": 0.1}
    if name == "mtan":
        base.update({"latent_dim": 16, "embed_time": 32, "learn_emb": True})
    elif name == "brits":
        base.update({"impute_weight": 1.0, "label_weight": 0.0})
    elif name == "dmm_mnar":
        base.update({"d_model": 128, "emb_dim": 64, "patch_size": 4,
                     "kernel_size": 1, "n_heads": 4, "d_inner": 64,
                     "d_k": 32, "d_v": 32})
    return base


def write_results(rows: list[dict], output_dir: Path) -> None:
    path = output_dir / "results.csv"
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    external_root = resolve_external_root(args.external_root)
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir
    ensure_dir(str(output_dir))

    base_cfg = load_yaml(str(Path(__file__).resolve().parent / "configs" / "base.yaml"))
    base_cfg["output_dir"] = str(output_dir)
    base_cfg["device"] = args.device
    base_cfg["train"]["batch_size"] = args.batch_size
    base_cfg["train"]["epochs"] = args.epochs
    base_cfg["train"]["num_workers"] = args.num_workers
    base_cfg["train"]["use_amp"] = bool(args.device == "cuda")

    all_rows: list[dict] = []
    for name in args.models:
        print("=" * 80)
        print(f"Running external baseline: {name}")
        print(f"External source root: {external_root}")
        model_rows = []
        for seed in args.seeds:
            cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base_cfg.items()}
            cfg["seed"] = int(seed)
            cfg["model"] = name
            set_seed(int(seed))
            train_loader, val_loader, test_loader, meta = build_dataloaders(cfg)
            model = build_external_model(
                name=name,
                input_dim=meta["input_dim"],
                seq_len=meta["seq_len"],
                cfg_model=model_cfg(name, args),
                external_root=str(external_root),
            )
            device = args.device if args.device == "cuda" and __import__("torch").cuda.is_available() else "cpu"
            trainer = Trainer(model=model, cfg=cfg, device=__import__("torch").device(device), meta=meta)
            result = trainer.train(train_loader, val_loader, test_loader)
            pred = trainer.predict_test(test_loader)
            records = _build_plot_records(
                pred["y_score_true"], pred["y_score_pred"],
                pred["y_delta_true"], pred["y_delta_pred"],
                pred["masks"], pred["uids"], name, int(seed),
                meta["y_score_mean"], meta["y_score_std"],
                meta["y_delta_mean"], meta["y_delta_std"],
            )
            _save_plot_data(records, name, int(seed), str(output_dir))
            row = {"model": name, "seed": int(seed)}
            row.update({f"test_{k}": v for k, v in result.test.items()
                        if k != "loss"})
            row["external_root"] = str(external_root)
            model_rows.append(row)
            print(row)
        all_rows.extend(model_rows)
        for key in [k for k in model_rows[0] if k.startswith("test_")]:
            vals = [r[key] for r in model_rows if r.get(key) is not None]
            if vals:
                print(f"{key}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    write_results(all_rows, output_dir)
    print(f"Saved external baseline results to {output_dir}")


if __name__ == "__main__":
    main()
