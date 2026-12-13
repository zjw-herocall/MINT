"""
P12 (PhysioNet-2012) Dataset Loader
"""

import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List, Dict, Any, Optional
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")


P12_PARAMETERS = [
]

P12_FEATURES = [
]


class P12Dataset(Dataset):

    def __init__(self, data: np.ndarray, labels: np.ndarray, masks: np.ndarray,
                 timestamps: np.ndarray, static_features: Optional[np.ndarray] = None,
                 is_regression: bool = False):

        self.data = torch.FloatTensor(data)
        self.is_regression = is_regression

        if is_regression:
            self.labels = torch.FloatTensor(labels)
        else:
            self.labels = torch.LongTensor(labels)

        self.masks = torch.FloatTensor(masks)
        if timestamps.ndim == 3 and timestamps.shape[-1] == 1:
            timestamps = timestamps.squeeze(-1)
        self.timestamps = torch.FloatTensor(timestamps)
        self.static_features = torch.FloatTensor(static_features) if static_features is not None else None


    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = {
            'data': self.data[idx],
            'label': self.labels[idx],
            'mask': self.masks[idx],
            'timestamps': self.timestamps[idx],
            'is_regression': self.is_regression
        }
        if self.static_features is not None:
            item['static'] = self.static_features[idx]
        return item

def load_p12_record(filepath: str) -> Optional[Dict]:
    """
    Returns:
        Dict with keys: 'arr' (time series data), 'times' (timestamps), 'pat_id', 'static'
    """
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()

        records = defaultdict(list)  # param -> [(time, value), ...]
        for line in lines[1:]:  
            parts = line.strip().split(',')
            if len(parts) >= 3:
                time_str = parts[0]
                param = parts[1]
                value_str = parts[2]
                try:
                    value = float(value_str)
                    time_parts = time_str.split(':')
                    minutes = int(time_parts[0]) * 60 + int(time_parts[1])
                    records[param].append((minutes, value))
                except:
                    continue

        static = {}
        for param in ['Age', 'Gender', 'Height', 'ICUType', 'Weight']:
            if param in records and len(records[param]) > 0:
                static[param] = np.mean([v for _, v in records[param]])
            else:
                static[param] = -1  

        all_times = set()
        for param_records in records.values():
            for t, _ in param_records:
                all_times.add(t)
        all_times = sorted(list(all_times))

        if len(all_times) == 0:
            return None

        n_features = len(P12_FEATURES)
        n_times = len(all_times)
        data = np.full((n_times, n_features), -1.0, dtype=np.float32) 
        masks = np.zeros((n_times, n_features), dtype=np.float32)

        time_to_idx = {t: i for i, t in enumerate(all_times)}

        for i, param in enumerate(P12_FEATURES):
            if param in records:
                for t, v in records[param]:
                    idx = time_to_idx[t]
                    data[idx, i] = v
                    masks[idx, i] = 1.0

        times = np.array(all_times, dtype=np.float32)

        return {
            'arr': data,
            'mask': masks,  
            'times': times,
            'static': static,
            'pat_id': os.path.basename(filepath)
        }
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None


def load_p12_raw_data(base_path: str) -> Tuple[List[Dict], np.ndarray]:

    all_records = []
    all_outcomes = []

    for set_name in ['set-a', 'set-b', 'set-c']:
        set_dir = os.path.join(base_path, set_name)
        outcome_file = os.path.join(base_path, f'Outcomes-{set_name.split("-")[1]}.txt')

        if not os.path.exists(set_dir):
            print(f"Warning: {set_dir} does not exist, skipping...")
            continue

        outcomes_df = np.loadtxt(outcome_file, delimiter=',', skiprows=1)
        all_outcomes.append(outcomes_df)
        
        files = [f for f in os.listdir(set_dir) if f.endswith('.txt')]
        loaded_count = 0
        for filename in files:
            filepath = os.path.join(set_dir, filename)
            record = load_p12_record(filepath)
            if record is not None:
                record['set'] = set_name
                record['record_id'] = int(filename.replace('.txt', ''))
                all_records.append(record)
                loaded_count += 1

    outcomes = np.vstack(all_outcomes)

    return all_records, outcomes

def get_data_split(base_path: str, split_type: str = 'random',
                   train_ratio: float = 0.7, val_ratio: float = 0.15,
                   task: str = 'saps1_regression') -> Tuple:
    """

    Returns:
        Ptrain, Pval, Ptest, ytrain, yval, ytest
    """
    records, outcomes = load_p12_raw_data(base_path)

    record_ids = outcomes[:, 0]  # RecordID

    if task == 'death_classification':
        y = outcomes[:, -1].reshape((-1, 1))
     
    elif task == 'saps1_regression':
        y = outcomes[:, 1].reshape((-1, 1))
    elif task == 'sofa_regression':
        y = outcomes[:, 2].reshape((-1, 1))
    else:
        raise ValueError(f"Unknown task: {task}")

    id_to_label = {int(record_id): float(label) for record_id, label in zip(record_ids, y.flatten())}

    valid_records = []
    valid_labels = []
    for record in records:
        rid = record.get('record_id', 0)
        if rid in id_to_label:
            record['label'] = id_to_label[rid]
            valid_records.append(record)
            valid_labels.append(id_to_label[rid])

    y = np.array(valid_labels).reshape(-1, 1)

    n = len(valid_records)
    if split_type == 'random':
        np.random.seed(42)
        indices = np.random.permutation(n)

        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        idx_train = indices[:train_end]
        idx_val = indices[train_end:val_end]
        idx_test = indices[val_end:]

        Ptrain = [valid_records[i] for i in idx_train]
        Pval = [valid_records[i] for i in idx_val]
        Ptest = [valid_records[i] for i in idx_test]

        ytrain = y[idx_train]
        yval = y[idx_val]
        ytest = y[idx_test]
    else:
        raise NotImplementedError(f"Split type '{split_type}' not implemented yet")

    return Ptrain, Pval, Ptest, ytrain, yval, ytest



def pad_and_truncate(records: List[Dict], max_len: int = 48, n_features: int = None,
                      is_regression: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
        data, masks, timestamps, labels
    """
    N = len(records)
    if n_features is None:
        n_features = records[0]['arr'].shape[1]

    n_ts_features = n_features

    data = np.zeros((N, max_len, n_ts_features * 2), dtype=np.float32)
    masks = np.zeros((N, max_len, n_ts_features), dtype=np.float32)
    timestamps = np.zeros((N, max_len), dtype=np.float32)
    if is_regression:
        labels = np.zeros(N, dtype=np.float32)
    else:
        labels = np.zeros(N, dtype=np.int64)

    for i, record in enumerate(records):
        arr = record['arr']
        times = record['times']
        record_mask = record.get('mask', None)  

        T_actual = min(len(arr), max_len)

        if T_actual > 0:
            arr_clip = arr[-max_len:]
            times_clip = times[-max_len:]

            timestamps[i, :T_actual] = times_clip / 60.0

            data[i, :T_actual, :n_ts_features] = arr_clip

            if record_mask is not None:
                mask_clip = record_mask[-max_len:]
                masks[i, :T_actual, :] = mask_clip
            else:
                masks[i, :T_actual, :] = (arr_clip != -1.0).astype(np.float32)

        labels[i] = record.get('label', 0)

    return data, masks, timestamps, labels

if __name__ == "__main__":
    print("Testing P12 data loader...")

    base_path = './dataset/P12'

    test_file = os.path.join(base_path, 'set-a', '132539.txt')
    print(f"\nTesting single record: {test_file}")
    record = load_p12_record(test_file)
    if record:
        print(f"  arr shape: {record['arr'].shape}")
        print(f"  times shape: {record['times'].shape}")
        print(f"  static: {record['static']}")
    else:
        print("  Failed to load record")

    print("\nDone!")
