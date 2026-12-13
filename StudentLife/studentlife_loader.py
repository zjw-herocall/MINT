"""StudentLife loader using the same batch contract as the P12 experiments.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


PHQ_COLUMNS = []
PHQ_MAP = {"Not at all": 0, "Several days": 1, "More than half the days": 2, "Nearly every day": 3}

FEATURES = [
]


class StudentLifeDataset(Dataset):
    def __init__(self, data, labels, masks, timestamps):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.masks = torch.tensor(masks, dtype=torch.float32)
        self.timestamps = torch.tensor(timestamps, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {"data": self.data[idx], "label": self.labels[idx],
                "mask": self.masks[idx], "timestamps": self.timestamps[idx]}


def collate_fn(batch):
    return {k: torch.stack([item[k] for item in batch]) for k in batch[0]}


def _numeric_series(frame, names):
    for name in names:
        if name in frame:
            values = pd.to_numeric(frame[name], errors="coerce").dropna().to_numpy()
            if len(values):
                return values
    if any(name in {"timestamp", "time", "start_timestamp", "start"} for name in names):
        index_values = pd.to_numeric(pd.Series(frame.index), errors="coerce").dropna().to_numpy()
        if len(index_values):
            return index_values
    return np.empty(0, dtype=np.float64)


def _read_events(path: Path):
    try:
        frame = pd.read_csv(path)
        frame.columns = [str(c).strip() for c in frame.columns]
        return frame
    except (pd.errors.EmptyDataError, UnicodeDecodeError, OSError):
        return pd.DataFrame()


def _participant_files(root: Path, uid: str):
    return {
    }


def _event_times(frame):
    return _numeric_series(frame, ["timestamp", "time", "start_timestamp", "start"])


def _interval_arrays(frame):
    starts = _numeric_series(frame, ["start_timestamp", "start"])
    ends = _numeric_series(frame, ["end_timestamp", "end"])
    n = min(len(starts), len(ends))
    return starts[:n], ends[:n]


def _aggregate_user(root: Path, uid: str, max_len: int):
    files = _participant_files(root, uid)
    frames = {name: _read_events(path) for name, path in files.items()}
    all_times = [t for frame in frames.values() if not frame.empty for t in [_event_times(frame)] if len(t)]
    if not all_times:
        return None
    origin = min(float(t.min()) for t in all_times)
    values = np.zeros((max_len, len(FEATURES)), dtype=np.float32)
    masks = np.zeros_like(values)

    def bins(times):
        return np.floor((times - origin) / 86400.0).astype(int)

    def add_counts(name, col):
        frame = frames[name]
        times = _event_times(frame)
        if len(times):
            for day in bins(times):
                if 0 <= day < max_len:
                    values[day, col] += 1.0
                    masks[day, col] = 1.0

    add_counts("call", 0)
    add_counts("sms", 1)
    add_counts("bluetooth", 2)
    add_counts("wifi", 8)

    for name, col in (("conversation", 3), ("dark", 4), ("phonecharge", 6), ("phonelock", 7)):
        frame = frames[name]
        starts, ends = _interval_arrays(frame)
        for start, end in zip(starts, ends):
            day = int(math.floor((start - origin) / 86400.0))
            if 0 <= day < max_len:
                values[day, col] += max(0.0, end - start) / 3600.0
                masks[day, col] = 1.0

    gps = frames["gps"]
    gps_times = _event_times(gps)
    speeds = _numeric_series(gps, ["speed"])
    for j, day in enumerate(bins(gps_times) if len(gps_times) else []):
        if 0 <= day < max_len:
            values[day, 5] += 1.0
            masks[day, 5] = 1.0
            if j < len(speeds) and np.isfinite(speeds[j]):
                values[day, 9] += float(speeds[j])
                masks[day, 9] = 1.0
    for day in range(max_len):
        if values[day, 5] > 0 and masks[day, 9] > 0:
            values[day, 9] /= values[day, 5]
    return values, masks, np.arange(max_len, dtype=np.float32)


def _load_labels(root: Path):
    frame = pd.read_csv(root / "survey" / "PHQ-9.csv")
    frame = frame[frame["type"].astype(str).str.lower().eq("pre")].copy()
    labels = {}
    for _, row in frame.iterrows():
        vals = [PHQ_MAP.get(str(row[col]).strip(), np.nan) for col in PHQ_COLUMNS]
        if np.isfinite(vals).all():
            labels[str(row["uid"])] = float(np.sum(vals))
    return labels


def load_studentlife_arrays(root, max_len=28, seed=42, train_ratio=.70, val_ratio=.15):
    root = Path(root)
    labels = _load_labels(root)
    records = []
    for uid, label in sorted(labels.items()):
        record = _aggregate_user(root, uid, max_len)
        if record is not None:
            x, m, t = record
            # Log transform count/duration features before train-only standardization.
            x[:, :9] = np.log1p(np.maximum(x[:, :9], 0.0))
            records.append((uid, x, m, t, label))
    if len(records) < 10:
        raise RuntimeError(f"Only {len(records)} valid StudentLife participants were found")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))
    n_train = int(len(records) * train_ratio)
    n_val = int(len(records) * (train_ratio + val_ratio))
    splits = [order[:n_train], order[n_train:n_val], order[n_val:]]
    train_x = np.stack([records[i][1] for i in splits[0]])
    train_m = np.stack([records[i][2] for i in splits[0]])
    mean = (train_x * train_m).sum(axis=(0, 1)) / np.maximum(train_m.sum(axis=(0, 1)), 1.0)
    var = (((train_x - mean) * train_m) ** 2).sum(axis=(0, 1)) / np.maximum(train_m.sum(axis=(0, 1)), 1.0)
    std = np.maximum(np.sqrt(var), 1e-6)

    loaders = []
    for split in splits:
        x = np.stack([records[i][1] for i in split])
        m = np.stack([records[i][2] for i in split])
        t = np.stack([records[i][3] for i in split])
        y = np.array([records[i][4] for i in split], dtype=np.float32)
        x = ((x - mean) / std) * m
        data = np.concatenate([x, m], axis=-1)
        loaders.append((data, y, m, t, [records[i][0] for i in split]))
    return loaders, {"input_dim": len(FEATURES), "seq_len": max_len,
                     "n_subjects": len(records), "features": FEATURES,
                     "label": "pre-study PHQ-9 total (0-27)", "mean": mean.tolist(), "std": std.tolist()}


def create_studentlife_data_loaders(config):
    splits, meta = load_studentlife_arrays(config.get("studentlife_base_path", "dataset/studentlife"),
                                           max_len=config.get("studentlife_max_len", 28),
                                           seed=config.get("split_seed", 42))
    loaders = []
    for data, y, m, t, _uids in splits:
        ds = StudentLifeDataset(data, y, m, t)
        loaders.append(DataLoader(ds, batch_size=config.get("batch_size", 16),
                                  shuffle=(len(loaders) == 0), num_workers=0,
                                  collate_fn=collate_fn))
    return (*loaders, meta)
