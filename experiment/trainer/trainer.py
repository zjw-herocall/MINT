from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
from torch.optim import AdamW
from tqdm import tqdm

from .loss import build_loss, denorm
from .metrics import compute_metrics

@dataclass
class TrainResult:
    best_val: Dict
    test: Dict
    best_epoch: int = 0


class Trainer:
    def __init__(self, model, cfg: Dict, device: torch.device, meta: Dict):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.meta = meta
        self.lambda_delta = float(cfg["train"].get("lambda_delta", 0.5))
        self.criterion = build_loss(cfg["train"].get("loss", "mse"), cfg)
        self.use_amp = cfg["train"].get("use_amp", False)
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None

        train_cfg = cfg["train"]
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        )

    def _to_device(self, batch: dict):
        return {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in batch.items()}

    def _run_epoch(self, loader, training: bool, epoch_idx: int, total_epochs: int):
        self.model.train(mode=training)
        losses = []

        preds_score, gts_score = [], []
        preds_delta, gts_delta = [], []

        phase = "train" if training else "val"
        pbar = tqdm(loader, desc=f"[{phase}] epoch {epoch_idx}/{total_epochs}", leave=True, dynamic_ncols=True)

        for batch in pbar:
            batch = self._to_device(batch)
            y_score = batch["y_score"]
            y_delta = batch["y_delta"]
            pred_score, pred_delta = self.model(batch)

            loss_score = self.criterion(pred_score, y_score)
            loss_delta = self.criterion(pred_delta, y_delta)
            loss = loss_score + self.lambda_delta * loss_delta

            if training:
                self.optimizer.zero_grad()
                if self.use_amp and self.scaler is not None:
                    with torch.cuda.amp.autocast():
                        loss = loss_score + self.lambda_delta * loss_delta
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), float(self.cfg["train"].get("grad_clip", 1.0))
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss = loss_score + self.lambda_delta * loss_delta
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), float(self.cfg["train"].get("grad_clip", 1.0))
                    )
                    self.optimizer.step()

            losses.append(float(loss.item()))
            pbar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "Ls": f"{loss_score.item():.4f}",
                    "Ld": f"{loss_delta.item():.4f}",
                }
            )

            y_score_den = denorm(y_score.detach(), self.meta["y_score_mean"], self.meta["y_score_std"]).cpu().numpy()
            p_score_den = denorm(pred_score.detach(), self.meta["y_score_mean"], self.meta["y_score_std"]).cpu().numpy()

            gts_score.append(y_score_den)
            preds_score.append(p_score_den)


        m_score = compute_metrics(np.concatenate(gts_score), np.concatenate(preds_score))

        out = {
            "loss": float(np.mean(losses)),
            "score_MAE": m_score["MAE"],
            "score_RMSE": m_score["RMSE"],
            "score_Spearman_rho": m_score["Spearman_rho"],
            "score_QWK": m_score["QWK"],
            "score_CCC": m_score["CCC"],
        }
        return out

    def train(self, train_loader, val_loader, test_loader) -> TrainResult:
        epochs = int(self.cfg["train"]["epochs"])
        patience = int(self.cfg["train"].get("patience", 10))
        min_epochs = int(self.cfg["train"].get("min_epochs", 1))

        best = None
        bad = 0
        best_state = None
        best_epoch = 0

        for epoch in range(1, epochs + 1):
            train_m = self._run_epoch(train_loader, training=True, epoch_idx=epoch, total_epochs=epochs)
            val_m = self._run_epoch(val_loader, training=False, epoch_idx=epoch, total_epochs=epochs)

            improved = (best is None) or (val_m["score_MAE"] < best["score_MAE"])
            if improved:
                best = val_m
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                best_epoch = epoch
                bad = 0
                tag = "BEST"
            else:
                bad += 1
                tag = f"bad={bad}/{patience}"

            print(
                f"Epoch {epoch}/{epochs} | "
                f"train_loss={train_m['loss']:.4f} score_MAE={train_m['score_MAE']:.4f} | "
                f"val_loss={val_m['loss']:.4f} score_MAE={val_m['score_MAE']:.4f}"
            )

            if (epoch >= min_epochs) and (bad >= patience):
                print(f"Early stopping triggered at epoch {epoch}.")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        else:
            raise RuntimeError("No validation checkpoint was selected")

        test_m = self._run_epoch(test_loader, training=False, epoch_idx=0, total_epochs=0)
        return TrainResult(best_val=best, test=test_m, best_epoch=best_epoch)

    def predict_test(self, test_loader):
        self.model.eval()
        preds_score, gts_score = [], []
        preds_delta, gts_delta = [], []
        masks_list, uids_list = [], []

        with torch.no_grad():
            for batch in test_loader:
                batch = self._to_device(batch)
                y_score = batch["y_score"]
                pred_score= self.model(batch)

                y_score_den = denorm(y_score, self.meta["y_score_mean"], self.meta["y_score_std"]).cpu().numpy()
                p_score_den = denorm(pred_score, self.meta["y_score_mean"], self.meta["y_score_std"]).cpu().numpy()

                gts_score.append(y_score_den)
                preds_score.append(p_score_den)

                masks_list.append(batch["mask"].cpu().numpy())
                uids = batch["uid"]
                if isinstance(uids, torch.Tensor):
                    uids_list.extend(uids.tolist())
                else:
                    uids_list.extend(uids)

        return {
            "y_score_true": np.concatenate(gts_score, axis=0),
            "y_score_pred": np.concatenate(preds_score, axis=0),
            "masks": np.concatenate(masks_list, axis=0),
            "uids": uids_list,
        }
