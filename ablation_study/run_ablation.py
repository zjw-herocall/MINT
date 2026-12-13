"""
Perform core structure ablation experiments, including:
1. A1: w/o Missingness Stream
2. A3: w/o Continuous-Time Dynamics
3. A4: w/o Prompt Alignment
4. A5: w/o Mechanism Bottleneck
5. A7: MINT w/o $\mathcal{L}_{\Delta}$

"""

import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from accelerate import Accelerator
from scipy.stats import spearmanr

script_dir = os.path.dirname(os.path.abspath(__file__)) 
project_root = os.path.dirname(script_dir)  

from ablation_study.models.ablation_models import get_ablation_variant

from data_provider.mydata_loader import create_mydata_dataloader
from utils.metrics import calculate_all_metrics, print_metrics


def parse_args():
    parser = argparse.ArgumentParser(description='Ablation Study Training')

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    parser.add_argument('--task_name', type=str, default='regression')
    parser.add_argument('--model_id', type=str, default='ablation_study')
    
    parser.add_argument('--root_path', type=str, default=os.path.join(project_root, 'dataset/ces'))
    parser.add_argument('--checkpoints', type=str, default=os.path.join(project_root, 'ablation_study/checkpoints/'))
    
    parser.add_argument('--llm_model', type=str, default='BERT', choices=['LLAMA', 'GPT2', 'BERT'])
    parser.add_argument('--llm_dim', type=int, default=768)
    parser.add_argument('--llm_layers', type=int, default=2)
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--d_ff', type=int, default=1024)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.3)

    parser.add_argument('--cde_type', type=str, default='dual', choices=['single', 'dual'])
    parser.add_argument('--vf_hidden', type=int, default=128)

    parser.add_argument('--seq_len', type=int, default=180)
    parser.add_argument('--pred_len', type=int, default=1)

    parser.add_argument('--target_mode', type=str, default='score', choices=['score', 'delta'])
    parser.add_argument('--use_user_embedding', action='store_true', default=True)
    parser.add_argument('--user_emb_dim', type=int, default=32)

    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--early_stop_metric', type=str, default='val_mae')
    parser.add_argument('--min_epochs', type=int, default=5)
    parser.add_argument('--use_amp', action='store_true', default=True)
    parser.add_argument('--variants', type=str, 
                       default='A7_no_delta_loss',
                       help='')

    
    return parser.parse_args()


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
def get_loss_function(args):
    if args.loss_type == 'mse':
        return nn.MSELoss(reduction='mean')
    elif args.loss_type == 'huber':
        return nn.HuberLoss(delta=1.0, reduction='mean')
    raise ValueError(f"Unknown loss type: {args.loss_type}")


def to_score_prediction(pred: torch.Tensor, args=None) -> torch.Tensor:
    if pred.dim() > 1 and pred.size(1) > 1:
        return torch.sigmoid(pred).sum(dim=1)
    return pred.squeeze(-1) if pred.dim() > 1 else pred


def map_phq4_score_to_level(raw_scores: torch.Tensor) -> torch.Tensor:
    y = torch.clamp(raw_scores.float(), min=0.0, max=12.0)
    level_ids = torch.zeros_like(y, dtype=torch.long)
    level_ids = torch.where(y < 2.5, torch.zeros_like(level_ids), level_ids)
    level_ids = torch.where((y >= 2.5) & (y < 5.5), torch.ones_like(level_ids), level_ids)
    level_ids = torch.where((y >= 5.5) & (y < 8.5), torch.full_like(level_ids, 2), level_ids)
    level_ids = torch.where(y >= 8.5, torch.full_like(level_ids, 3), level_ids)
    return level_ids


def train_epoch(model, train_loader, criterion, optimizer, accelerator, args):
    model.train()
    total_loss = 0
    num_batches = 0
    device = next(model.parameters()).device
    
    pbar = tqdm(train_loader, desc='  [training]', ncols=100,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')
    
    for batch in pbar:
        out = model(
            x_enc=batch['data'],
            mask=batch['mask'],
            timestamps=batch.get('timestamps', None),
            uid_idx=batch.get('uid_idx', None),
            return_auxiliary=True,
        )
        
        if isinstance(out, tuple) and len(out) >= 2:
            predictions, aux = out[0], out[1]
        else:
            predictions = out
            aux = {}
        
        y_score = batch['y_score'].squeeze(-1)
        y_delta = batch['y_delta'].squeeze(-1)
        
        if isinstance(predictions, tuple):
            pred_score, pred_delta = predictions
            pred_score = to_score_prediction(pred_score)
            pred_delta = to_score_prediction(pred_delta)
        else:
            pred_score = to_score_prediction(predictions)
            pred_delta = torch.zeros_like(pred_score)

        loss_score = criterion(pred_score, y_score)
        loss_delta = criterion(pred_delta, y_delta)

        if getattr(args, 'variance_loss_weight', 0) > 0:
            pred_std_s = pred_score.std().clamp(min=1e-6)
            label_std_s = y_score.std().clamp(min=1e-6)
            loss_score = loss_score + args.variance_loss_weight * (pred_std_s - label_std_s).pow(2)
        
        multitask_lambda = float(getattr(args, 'delta_loss_weight', 0.5))
        loss = loss_score + multitask_lambda * loss_delta
        
        accelerator.backward(loss)
        
        if getattr(args, 'grad_clip', 0) and args.grad_clip > 0:
            accelerator.clip_grad_norm_(model.parameters(), args.grad_clip)
        
        optimizer.step()
        optimizer.zero_grad()
        
        total_loss += loss.item()
        num_batches += 1
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'avg': f'{total_loss/num_batches:.4f}'})
    
    return total_loss / num_batches


def validate(model, val_loader, criterion, accelerator, args):
    model.eval()
    total_loss = 0
    num_batches = 0
    all_preds = []
    all_labels = []
    all_missing_rates = []
    
    pbar = tqdm(val_loader, desc='  [validate]', ncols=100,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')
    
    with torch.no_grad():
        for batch in pbar:
            out = model(
                x_enc=batch['data'],
                mask=batch['mask'],
                timestamps=batch.get('timestamps', None),
                uid_idx=batch.get('uid_idx', None),
            )
            
            if isinstance(out, tuple):
                predictions = out[0]
            else:
                predictions = out
            
            y_score = batch['y_score'].squeeze(-1)
            y_delta = batch['y_delta'].squeeze(-1)
            
            if isinstance(predictions, tuple):
                pred_score, _ = predictions
                pred_score = to_score_prediction(pred_score)
            else:
                pred_score = to_score_prediction(predictions)

            loss_score = criterion(pred_score, y_score)
            loss_delta = criterion(torch.zeros_like(pred_score), y_delta)
            multitask_lambda = float(getattr(args, 'delta_loss_weight', 0.5))
            loss = loss_score + multitask_lambda * loss_delta
            
            total_loss += loss.item()
            num_batches += 1

            all_preds.append(pred_score.cpu().numpy())
            all_labels.append(y_score.cpu().numpy())

            missing_rate = (1 - batch['mask'].float().mean(dim=(1, 2))).cpu().numpy()
            all_missing_rates.append(missing_rate)
    
    avg_loss = total_loss / num_batches
    

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_missing_rates = np.concatenate(all_missing_rates)
    
    if hasattr(val_loader.dataset, 'target_scaler_score'):
        all_preds_original = val_loader.dataset.target_scaler_score.inverse_transform(
            all_preds.reshape(-1, 1)
        ).flatten()
        all_labels_original = val_loader.dataset.target_scaler_score.inverse_transform(
            all_labels.reshape(-1, 1)
        ).flatten()
    else:
        all_preds_original = all_preds
        all_labels_original = all_labels

    rank_metrics = calculate_all_metrics(all_labels_original, all_preds_original, min_rating=0, max_rating=12)

    err_metrics = calculate_all_metrics(all_labels_original, all_preds_original, min_rating=0, max_rating=12)
    
    metrics = {
        'MAE': err_metrics['MAE'],
        'RMSE': err_metrics['RMSE'],
        'Spearman_rho': rank_metrics['Spearman_rho'],
        'Spearman_p': rank_metrics['Spearman_p'],
        'QWK': rank_metrics['QWK'],
        'CCC': rank_metrics['CCC'],
    }
    
    return avg_loss, metrics, all_missing_rates


def test(model, test_loader, criterion, accelerator, args):
    model.eval()
    all_missing_rates = []
    all_preds_raw = []
    all_labels_raw = []
    
    pbar = tqdm(test_loader, desc='  [test]', ncols=100)
    
    with torch.no_grad():
        for batch in pbar:
            out = model(
                x_enc=batch['data'],
                mask=batch['mask'],
                timestamps=batch.get('timestamps', None),
                uid_idx=batch.get('uid_idx', None),
            )
            
            if isinstance(out, tuple):
                predictions = out[0]
            else:
                predictions = out
            
            y_score = batch['y_score'].squeeze(-1)
            
            if isinstance(predictions, tuple):
                pred_score, _ = predictions
                pred_score = to_score_prediction(pred_score)
            else:
                pred_score = to_score_prediction(predictions)

            all_preds_raw.append(pred_score.cpu().numpy())
            all_labels_raw.append(y_score.cpu().numpy())

            missing_rate = (1 - batch['mask'].float().mean(dim=(1, 2))).cpu().numpy()
            all_missing_rates.append(missing_rate)
    
    all_preds_raw = np.concatenate(all_preds_raw)
    all_labels_raw = np.concatenate(all_labels_raw)
    all_missing_rates = np.concatenate(all_missing_rates)

    if hasattr(test_loader.dataset, 'target_scaler_score'):
        all_preds_original = test_loader.dataset.target_scaler_score.inverse_transform(
            all_preds_raw.reshape(-1, 1)
        ).flatten()
        all_labels_original = test_loader.dataset.target_scaler_score.inverse_transform(
            all_labels_raw.reshape(-1, 1)
        ).flatten()
    else:
        all_preds_original = all_preds_raw
        all_labels_original = all_labels_raw

    rank_metrics = calculate_all_metrics(all_labels_original, all_preds_original, min_rating=0, max_rating=12)
    
    preds_tensor = torch.as_tensor(all_preds_original, dtype=torch.float32)
    err_metrics = calculate_all_metrics(all_labels_original, all_preds_original, min_rating=0, max_rating=12)
    
    metrics = {
        'MAE': err_metrics['MAE'],
        'RMSE': err_metrics['RMSE'],
        'Spearman_rho': rank_metrics['Spearman_rho'],
        'Spearman_p': rank_metrics['Spearman_p'],
        'QWK': rank_metrics['QWK'],
        'CCC': rank_metrics['CCC'],
    }

    return metrics

def main():
    args = parse_args()
    set_seed(args.seed)

    train_loader = create_mydata_dataloader(
        root_path=args.root_path,
        flag='train',
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_explanation=False,
        enable_label_propagation=False,
        target_mode=args.target_mode,
    )
    
    val_loader = create_mydata_dataloader(
        root_path=args.root_path,
        flag='val',
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_explanation=False,
        train_dataset=train_loader.dataset,
        enable_label_propagation=False,
        target_mode=args.target_mode,
    )
    
    test_loader = create_mydata_dataloader(
        root_path=args.root_path,
        flag='test',
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_explanation=False,
        train_dataset=train_loader.dataset,
        enable_label_propagation=False,
        target_mode=args.target_mode,
    )

    args.enc_in = len(getattr(train_loader.dataset, 'feature_cols', []))
    args.num_users = int(getattr(train_loader.dataset, 'num_users', 1))
    args.feature_cols = list(getattr(train_loader.dataset, 'feature_cols', []))

    if getattr(args, 'bound_score_output', True):
        tss = getattr(train_loader.dataset, 'target_scaler_score', None)
        if tss is not None and hasattr(tss, 'mean_') and hasattr(tss, 'scale_'):
            mean_s = float(tss.mean_[0])
            scale_s = float(tss.scale_[0]) if float(tss.scale_[0]) > 1e-8 else 1.0
            args.score_min = (0.0 - mean_s) / scale_s
            args.score_max = (12.0 - mean_s) / scale_s

    variants = ['full_mint'] if args.run_full_only else [v.strip() for v in args.variants.split(',') if v.strip()]
    results_dir = os.path.join(args.checkpoints, 'results')
    os.makedirs(results_dir, exist_ok=True)
    all_results = {}
    for variant_name in variants:
        metrics, plot_data, best_epoch = run_variant_training(
            args, variant_name, train_loader, val_loader, test_loader
        )
        all_results[variant_name] = {
            'test_metrics': {k: float(v) for k, v in metrics.items()},
            'best_epoch': int(best_epoch),
        }
    with open(os.path.join(results_dir, 'ablation_results.json'), 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)

if __name__ == '__main__':
    main()
