import os
from alibabacloud_ecs20140526.client import Client as Ecs20140526Client
from alibabacloud_ecs20140526 import models as ecs_20140526_models
from alibabacloud_tea_openapi import models as open_api_models 
"""
Custom data loader - supports regression + interpretation generation (CoT inference)
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import warnings
import os
warnings.filterwarnings('ignore')


FEATURE_TAXONOMY = {
    "Daily passive signals ": [
        "call_in_num_ep_0","call_out_num_ep_0","sms_in_num_ep_0","sms_out_num_ep_0","act_on_foot_ep_0","act_still_ep_0","sleep_start",
    ],
    "14 day behavioral summaries": [
        "sleep_dur_mean_14d", "sleep_start_std_14d", "act_foot_sum_14d", "act_still_ratio_14d",
        "audio_convo_sum_14d", "home_convo_ratio_14d", "unlock_dur_avg_14d", "loc_dist_max_std_14d", "loc_visit_mean_14d",
    ],
    "Personalized passive dynamics ": [
        "act_foot_slope_14d", "sleep_dur_zscore_uid", "audio_convo_slope_14d", "act_still_ratio_slope_14d", "social_active_diff_uid", 
    ],
    "Sensing availability and engagement ": [
        "sensor_observation_rate_14d", "max_consecutive_missing", "low_sleep_days", "high_still_days",
    ],
}

class CESDataDataset(Dataset):
    
    def __init__(
        self,
        root_path='./dataset/ces',
        flag='train',
        seq_len=180,
        pred_len=1,
        features='M',
        target='phq4_score',
        target_mode='delta',
        scale=True,
        use_explanation=False,
        explanation_path=None,
        scaler=None,
        target_scaler_score=None,
        target_scaler_delta=None,
        feature_mean=None,
        feature_std=None,
        enable_label_propagation=False,
        propagation_window=5,
        propagation_decay=0.85,
        propagation_conf_alpha=0.5,
        propagation_confidence_max_score=12.0,
        uid2idx=None,
    ):
        self.root_path = root_path
        self.flag = flag
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.features = features
        self.target = target
        self.target_mode = str(target_mode).lower()
        if self.target_mode not in ('score', 'delta'):
            raise ValueError(f"target_mode must be 'score' or 'delta', got: {target_mode}")
        self.scale = scale
        self.use_explanation = use_explanation
        self.explanation_path = explanation_path
        self.feature_cols = []
        self.feature_groups = {}
        self._external_scaler = scaler
        self._external_target_scaler_score = target_scaler_score
        self._external_target_scaler_delta = target_scaler_delta
        self._external_feature_mean = feature_mean
        self._external_feature_std = feature_std
        self._external_uid2idx = uid2idx

        self.enable_label_propagation = bool(enable_label_propagation)
        self.propagation_window = int(propagation_window)
        self.propagation_decay = float(propagation_decay)
        self.propagation_conf_alpha = float(propagation_conf_alpha)
        self.propagation_confidence_max_score = float(propagation_confidence_max_score)

        self.__read_data__()
    
    def __read_data__(self):
      
        if self.flag == 'train':
            data_file = 'train.csv'
        elif self.flag == 'val':
            data_file = 'val.csv'
        else:  # test
            data_file = 'test.csv'
        
        file_path = os.path.join(self.root_path, data_file)
       
        df_raw = pd.read_csv(file_path)
      
        exclude = {'uid', 'day', self.target, 'phq4_label', 'phq4_score'}
        self.feature_cols = [c for c in df_raw.columns if c not in exclude]
        self.feature_groups = infer_feature_groups_local(self.feature_cols)

        sequences = []
        user_ids = df_raw['uid'].unique()


        for uid in tqdm(user_ids, desc=f"  Processing users", ncols=80):
            user_data = df_raw[df_raw['uid'] == uid].sort_values('day').reset_index(drop=True)

            if len(user_data) < self.seq_len + self.pred_len:
                continue

            if self.enable_label_propagation:

                day_to_idx = {int(d): i for i, d in enumerate(user_data['day'].values)}
                for _, r in prop_df.iterrows():
                    day_v = int(r['day'])
                    if day_v not in day_to_idx:
                        continue
                    idx = day_to_idx[day_v]

                    if idx < self.seq_len:
                        continue

                    seq_data = user_data.iloc[idx - self.seq_len: idx]
                    if len(seq_data) < self.seq_len:
                        continue

                    current_score = float(r['label'])
                    target_weight = float(r['weight'])

                    history_valid = user_data[(user_data['day'] < day_v) & user_data[self.target].notna() & (user_data[self.target] >= 0)]
                    if history_valid.empty:
                        continue
                    prev_score = float(history_valid.iloc[-1][self.target])
                    score_label = current_score
                    delta_label = current_score - prev_score

                    target_data = pd.DataFrame({
                        'y_score': [score_label],
                        'y_delta': [delta_label],
                    })

                    sequences.append({
                        'uid': uid,
                        'start_day': seq_data['day'].iloc[0],
                        'end_day': day_v,
                        'seq_data': seq_data,
                        'target_data': target_data,
                        'raw_y_score': score_label,
                        'raw_y_delta': delta_label,
                        'sample_weight': target_weight,
                        'is_propagated': True,
                        'current_score': current_score,
                        'prev_score': prev_score,
                    })
            else:
                valid_label_mask = user_data[self.target].notna() & (user_data[self.target] >= 0)
                valid_label_indices = user_data.index[valid_label_mask]

                for idx in valid_label_indices:
                    if idx < self.seq_len:
                        continue
                    seq_data = user_data.iloc[idx - self.seq_len: idx]

                    target_data = user_data.iloc[idx: idx + self.pred_len]
                    if len(target_data) < self.pred_len:
                        continue
                    if target_data[self.target].isna().any() or (target_data[self.target] < 0).any():
                        continue

                    current_score = float(target_data[self.target].values[0])
                    history_valid = user_data.iloc[:idx]
                    history_valid = history_valid[history_valid[self.target].notna() & (history_valid[self.target] >= 0)]
                    if history_valid.empty:
                        continue
                    prev_score = float(history_valid.iloc[-1][self.target])
                    score_label = current_score
                    delta_label = current_score - prev_score

                    target_data = pd.DataFrame({
                        'y_score': [score_label],
                        'y_delta': [delta_label],
                    })
                    sequences.append({
                        'uid': uid,
                        'start_day': seq_data['day'].iloc[0],
                        'end_day': user_data.loc[idx, 'day'],
                        'seq_data': seq_data,
                        'target_data': target_data,
                        'raw_y_score': score_label,
                        'raw_y_delta': delta_label,
                        'sample_weight': 1.0,
                        'is_propagated': False,
                        'current_score': current_score,
                        'prev_score': prev_score,
                    })

        self.sequences = sequences


        if self.flag == 'train' or self._external_uid2idx is None:
            uniq_uids = sorted({str(seq['uid']) for seq in self.sequences})
            self.uid2idx = {u: i for i, u in enumerate(uniq_uids)}
        else:
            self.uid2idx = dict(self._external_uid2idx)
        self.num_users = int(len(self.uid2idx))
    
    def __getitem__(self, index):
       
        seq = self.sequences[index]

        seq_x = seq['seq_data'][self.feature_cols].values.astype(np.float32)  # [seq_len, n_features]
      
        mask = (seq_x != -1).astype(np.float32)  # [seq_len, n_features]

        if self.scale:
            seq_x_filled = seq_x.copy()
            missing_pos = (mask == 0)
            if missing_pos.any():
                seq_x_filled[missing_pos] = np.take(self.feature_mean, np.where(missing_pos)[1])
            seq_x = (seq_x_filled - self.feature_mean) / self.feature_std
            seq_x[missing_pos] = 0.0
        else:
            seq_x[seq_x == -1] = 0.0

        seq_y_score = seq['target_data']['y_score'].values.astype(np.float32)
        seq_y_delta = seq['target_data']['y_delta'].values.astype(np.float32)

        if self.scale:
            seq_y_score = self.target_scaler_score.transform(seq_y_score.reshape(-1, 1)).flatten()
            seq_y_delta = self.target_scaler_delta.transform(seq_y_delta.reshape(-1, 1)).flatten()

        timestamps = np.arange(self.seq_len, dtype=np.float32)
        
        raw_y_score = float(seq.get('raw_y_score', seq['target_data']['y_score'].values[0]))
        raw_y_delta = float(seq.get('raw_y_delta', seq['target_data']['y_delta'].values[0]))
        sample_weight = float(seq.get('sample_weight', 1.0))
        uid_idx = int(self.uid2idx.get(str(seq['uid']), 0))
        out = {
            'data': torch.from_numpy(seq_x),
            'mask': torch.from_numpy(mask),
            'timestamps': torch.from_numpy(timestamps),
            'y_score': torch.from_numpy(seq_y_score),
            'y_delta': torch.from_numpy(seq_y_delta),
            'raw_y_score': torch.tensor([raw_y_score], dtype=torch.float32),
            'raw_y_delta': torch.tensor([raw_y_delta], dtype=torch.float32),
            'sample_weight': torch.tensor([sample_weight], dtype=torch.float32),
            'uid_idx': torch.tensor([uid_idx], dtype=torch.long),
            'uid': seq['uid'],
            'prev_phq': torch.tensor([float(seq.get('prev_score', 0.0))], dtype=torch.float32),
        }
        if self.use_explanation:
            if self.explanations is not None:
                out['explanation'] = self.explanations[index]
            else:
                phq4 = float(seq['target_data']['y_score'].values[0])
                out['explanation'] = (
                    f"Predicted PHQ-4 reference score is {phq4:.1f}. "
                    "Please summarize current severity, trajectory (delta), likely behavioral indicators, risk level, and recommended intervention using available time-series and missingness signals."
                )
        return out
    
    def __len__(self):
        return len(self.sequences)

def create_ces_dataloader(
    root_path='./dataset/ces',
    flag='train',
    seq_len=180,
    batch_size=64,
    num_workers=0,
    shuffle=None,
    use_explanation=False,
    explanation_path=None,
    train_dataset=None,
    use_balanced_sampler=False,
    num_bins=4,
    sampler_power=0.5,
    enable_label_propagation=False,
    propagation_window=5,
    propagation_decay=0.85,
    propagation_conf_alpha=0.5,
    propagation_confidence_max_score=12.0,
):
    
    if shuffle is None:
        shuffle = (flag == 'train')
    if explanation_path is None and use_explanation:
        explanation_path = os.path.join(root_path, f'explanations_{flag}.txt')
    
    scaler = None
    target_scaler_score = None
    target_scaler_delta = None
    feature_mean = None
    feature_std = None
    uid2idx = None
    if flag in ('val', 'test') and train_dataset is not None:
        scaler = getattr(train_dataset, 'scaler', None)
        target_scaler_score = getattr(train_dataset, 'target_scaler_score', None)
        target_scaler_delta = getattr(train_dataset, 'target_scaler_delta', None)
        feature_mean = getattr(train_dataset, 'feature_mean', None)
        feature_std = getattr(train_dataset, 'feature_std', None)
        uid2idx = getattr(train_dataset, 'uid2idx', None)
        target_mode = getattr(train_dataset, 'target_mode', target_mode)
    
    dataset = CESDataDataset(
        root_path=root_path,
        flag=flag,
        seq_len=seq_len,
        use_explanation=use_explanation,
        explanation_path=explanation_path,
        scaler=scaler,
        target_scaler_score=target_scaler_score,
        target_scaler_delta=target_scaler_delta,
        feature_mean=feature_mean,
        feature_std=feature_std,
        enable_label_propagation=enable_label_propagation,
        propagation_window=propagation_window,
        propagation_decay=propagation_decay,
        propagation_conf_alpha=propagation_conf_alpha,
        propagation_confidence_max_score=propagation_confidence_max_score,
        target_mode=target_mode,
        uid2idx=uid2idx,
    )

    sampler = None
    use_balanced_sampler = bool(use_balanced_sampler and flag == 'train')
    if use_balanced_sampler:
        raw_scores = np.asarray([
            float(seq['target_data']['y_score'].values[0])
            for seq in dataset.sequences
        ], dtype=np.float32)

        if str(getattr(dataset, 'target_mode', 'score')) == 'delta':
            raw_scores = np.asarray([
                float(seq['target_data']['y_delta'].values[0])
                for seq in dataset.sequences
            ], dtype=np.float32)
            n_bins = max(2, int(num_bins))
            s_min = float(raw_scores.min())
            s_max = float(raw_scores.max())
            if abs(s_max - s_min) < 1e-8:
                sample_weights = np.ones_like(raw_scores, dtype=np.float32)
                bin_ids = np.zeros_like(raw_scores, dtype=np.int64)
                n_bins = 1
            else:
                edges = np.linspace(s_min, s_max, n_bins + 1, dtype=np.float32)
                bin_ids = np.digitize(raw_scores, edges[1:-1], right=False).astype(np.int64)
                counts = np.bincount(bin_ids, minlength=n_bins).astype(np.float32)
                counts[counts == 0] = 1.0
                inv_freq = 1.0 / counts
                sample_weights = inv_freq[bin_ids]
        else:
            raw_scores = np.clip(raw_scores, 0.0, 12.0)
            bin_ids = np.zeros_like(raw_scores, dtype=np.int64)
            bin_ids[(raw_scores >= 3.0) & (raw_scores <= 5.0)] = 1
            bin_ids[(raw_scores >= 6.0) & (raw_scores <= 8.0)] = 2
            bin_ids[raw_scores >= 9.0] = 3

            counts = np.bincount(bin_ids, minlength=4).astype(np.float32)
            counts[counts == 0] = 1.0
            inv_freq = 1.0 / counts
            sample_weights = inv_freq[bin_ids]

            level_factors = np.asarray([1.0, 1.0, 1.15, 1.30], dtype=np.float32)
            sample_weights = sample_weights * level_factors[bin_ids]

        power = float(sampler_power)
        if power != 1.0:
            sample_weights = np.power(sample_weights, power)

        sample_weights = sample_weights / (sample_weights.mean() + 1e-12)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle if sampler is None else False),
        sampler=sampler,
        num_workers=num_workers,
        drop_last=(flag == 'train'),
        collate_fn=collate_fn
    )
    
    return dataloader

def collate_fn(batch):

    data = torch.stack([item['data'] for item in batch])
    mask = torch.stack([item['mask'] for item in batch])
    timestamps = torch.stack([item['timestamps'] for item in batch])
    y_score = torch.stack([item['y_score'] for item in batch])
    y_delta = torch.stack([item['y_delta'] for item in batch])
    raw_y_score = torch.stack([item['raw_y_score'] for item in batch])
    raw_y_delta = torch.stack([item['raw_y_delta'] for item in batch])
    prev_phq = torch.stack([item['prev_phq'] for item in batch])
    sample_weight = torch.stack([item['sample_weight'] for item in batch])
    uid_idx = torch.stack([item['uid_idx'] for item in batch])
    uids = [item['uid'] for item in batch]
    out = {
        'data': data,
        'mask': mask,
        'timestamps': timestamps,
        'time': timestamps,  
        'y_score': y_score,
        'y_delta': y_delta,
        'raw_y_score': raw_y_score,
        'raw_y_delta': raw_y_delta,
        'prev_phq': prev_phq,
        'sample_weight': sample_weight,
        'uid_idx': uid_idx,
        'uids': uids
    }
    if 'explanation' in batch[0]:
        out['explanations'] = [item['explanation'] for item in batch]
    return out


if __name__ == '__main__':

    train_loader = create_ces_dataloader(
        root_path='./dataset/ces',
        flag='train',
        seq_len=180,
        batch_size=64
    )
    
    
