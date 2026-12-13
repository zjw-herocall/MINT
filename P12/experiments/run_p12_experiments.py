#!/usr/bin/env python3
"""
P12 (PhysioNet-2012) Experimental Comparison Script

"""

import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)  # experiments -> P12 -> project_root
experiments_dir = script_dir

try:
    from P12.p12_loader import create_p12_data_loaders
    from P12.p12_utils import evaluate_pytorch_model, evaluate_sklearn_model, print_evaluation_results
except ImportError as e:
    print(f"Import error: {e}")
    sys.path.insert(0, experiments_dir)
    from p12_loader import create_p12_data_loaders
    from p12_utils import evaluate_pytorch_model, evaluate_sklearn_model, print_evaluation_results

import argparse
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
from typing import Dict, Any



def train_pytorch_model(model, train_loader, val_loader, test_loader, config: Dict[str, Any],
                       is_mint_model: bool = False, is_regression: bool = True) -> Dict[str, float]:

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.get('learning_rate', 0.001),
        weight_decay=config.get('weight_decay', 0.01)
    )

    if is_regression:
        criterion = nn.MSELoss()
        scheduler_mode = 'min'  
    else:
        criterion = nn.CrossEntropyLoss()
        scheduler_mode = 'max' 

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=scheduler_mode, factor=0.5, patience=3, verbose=True
    )

    num_epochs = config.get('num_epochs', 50)
    best_val_metric = float('inf') if is_regression else 0.0
    best_epoch = 0
    patience = config.get('patience', 10)
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        train_batches = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False):
            data = batch['data'].to(device)
            labels = batch['label'].to(device)
            masks = batch['mask'].to(device)
            timestamps = batch['timestamps'].to(device)

            optimizer.zero_grad()


            outputs = model(data, masks, timestamps)

            if is_regression:
                prediction = outputs['prediction']
                loss = criterion(prediction, labels)
            else:
                logits = outputs['logits']
                loss = criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            train_batches += 1

        avg_train_loss = train_loss / max(train_batches, 1)

        model.eval()
        val_loss = 0.0
        val_batches = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Val Epoch {epoch+1}", leave=False):
                data = batch['data'].to(device)
                labels = batch['label'].to(device)
                masks = batch['mask'].to(device)
                timestamps = batch['timestamps'].to(device)

                outputs = model(data, masks, timestamps)

                if is_regression:
                    prediction = outputs['prediction']
                    loss = criterion(prediction, labels)
                    preds_np = prediction.cpu().numpy()
                else:
                    logits = outputs['logits']
                    loss = criterion(logits, labels)
                    probs = torch.softmax(logits, dim=1)
                    preds_np = probs[:, 1].cpu().numpy()

                val_loss += loss.item()
                val_batches += 1

                labels_np = labels.cpu().numpy()

                valid_mask = ~np.isnan(preds_np)
                all_preds.extend(preds_np[valid_mask])
                all_labels.extend(labels_np[valid_mask])

        avg_val_loss = val_loss / max(val_batches, 1)

        if is_regression:
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            val_mse = mean_squared_error(all_labels, all_preds)
            val_mae = mean_absolute_error(all_labels, all_preds)
            val_r2 = r2_score(all_labels, all_preds)

            print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, "
                  f"Val MSE={val_mse:.4f}, MAE={val_mae:.4f}, R2={val_r2:.4f}")

            scheduler.step(val_mse)

            current_metric = val_mae
            is_better = current_metric < best_val_metric
        else:
            from sklearn.metrics import roc_auc_score, average_precision_score

            if len(all_preds) < 2 or len(set(all_labels)) < 2:
                print(f"WARNING: Not enough valid predictions for AUC calculation (epoch {epoch+1})")
                val_auc = 0.0
                val_aupr = 0.0
            else:
                try:
                    val_auc = roc_auc_score(all_labels, all_preds)
                    val_aupr = average_precision_score(all_labels, all_preds)
                except Exception as e:
                    print(f"WARNING: AUC calculation failed: {e}")
                    val_auc = 0.0
                    val_aupr = 0.0

            print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, "
                  f"Val AUC={val_auc:.4f}")

            scheduler.step(val_aupr)
            current_metric = val_auc
            is_better = current_metric > best_val_metric
        if is_better:
            best_val_metric = current_metric
            best_epoch = epoch + 1
            patience_counter = 0
            torch.save(model.state_dict(), config.get('model_save_path', 'best_model.pt'))
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    checkpoint_path = config.get('model_save_path', 'best_model.pt')
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    print(f"Loaded validation-MAE-best checkpoint from epoch {best_epoch}: {checkpoint_path}")
    metrics = evaluate_pytorch_model(model, test_loader, device, is_regression=is_regression)
    return metrics


def train_sklearn_model(model, train_loader, val_loader, test_loader, config: Dict[str, Any]) -> Dict[str, float]:
    task = config.get('p12_task', 'saps1_regression')
    is_regression = (task != 'death_classification')

    all_data = []
    all_labels = []
    all_masks = []
    all_timestamps = []

    for batch in tqdm(train_loader, desc="Collecting training data"):
        all_data.append(batch['data'].numpy())
        all_labels.append(batch['label'].numpy())
        all_masks.append(batch['mask'].numpy())
        all_timestamps.append(batch['timestamps'].numpy())

    train_data = np.concatenate(all_data, axis=0)
    train_labels = np.concatenate(all_labels, axis=0)
    train_masks = np.concatenate(all_masks, axis=0)
    train_timestamps = np.concatenate(all_timestamps, axis=0)

    print(f"Training data shape: {train_data.shape}")

    print("Training sklearn model...")
    model.fit(train_data, train_labels, train_masks, train_timestamps)

    metrics = evaluate_sklearn_model(model, test_loader, is_regression=is_regression)
    return metrics

SKLEARN_MODELS = ['xgboost']

MINT_MODELS = ['ours', 'mint']


def run_single_experiment(model_name: str, config: Dict[str, Any],
                          train_loader, val_loader, test_loader, seed: int = 42) -> Dict[str, float]:


    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    task = config.get('p12_task', 'saps1_regression')
    is_regression = (task != 'death_classification')

    if is_regression:
        print(f"Task: Regression")
    else:
        print(f"Task: Death Classification")

    try:
        model = create_model_adapter(model_name, config)

        model_key = model_name.lower().replace('-', '').replace('_', '')
        is_sklearn = model_name in SKLEARN_MODELS

        if hasattr(model, 'predict') and not hasattr(model, 'to'):
            is_sklearn = True
        is_mint_model = model_name.lower() in MINT_MODELS

        if is_sklearn:
            metrics = train_sklearn_model(model, train_loader, val_loader, test_loader, config)
        else:
            metrics = train_pytorch_model(
                model, train_loader, val_loader, test_loader, config,
                is_mint_model=is_mint_model,
                is_regression=is_regression
            )

        print_evaluation_results(model_name, metrics, is_regression=is_regression)
        return metrics

    except Exception as e:
        print(f"Error in {model_name} experiment: {e}")
        import traceback
        traceback.print_exc()
        if is_regression:
            return {
                'mse': 0.0,
                'rmse': 0.0,
                'mae': 0.0,
                'r2': 0.0
            }
        else:
            return {
                'accuracy': 0.0,
                'f1_macro': 0.0,
                'f1_weighted': 0.0,
                'precision_macro': 0.0,
                'recall_macro': 0.0,
                'auc': 0.0,
                'aupr': 0.0
            }


def run_multiple_seeds_experiment(model_name: str, config: Dict[str, Any],
                                 train_loader, val_loader, test_loader) -> Dict[str, Any]:
    task = config.get('p12_task', 'saps1_regression')
    is_regression = (task != 'death_classification')

    seeds = config.get('random_seeds', [42, 123, 2025])
    use_multiple_seeds = config.get('use_multiple_seeds', True)

    if not use_multiple_seeds or len(seeds) == 1:
        metrics = run_single_experiment(
            model_name, config,
            train_loader, val_loader, test_loader, seeds[0]
        )

        if is_regression:
            return {
                'model_name': model_name,
                'num_seeds': 1,
                'seeds_used': seeds[:1],
                'single_result': metrics,
                'summary': {
                    'mean_mse': metrics['mse'],
                    'std_mse': 0.0,
                    'mean_rmse': metrics['rmse'],
                    'std_rmse': 0.0,
                    'mean_mae': metrics['mae'],
                    'std_mae': 0.0,
                    'mean_r2': metrics['r2'],
                    'std_r2': 0.0
                }
            }
        else:
            return {
                'model_name': model_name,
                'num_seeds': 1,
                'seeds_used': seeds[:1],
                'single_result': metrics,
                'summary': {
                    'mean_accuracy': metrics['accuracy'],
                    'std_accuracy': 0.0,
                    'mean_f1_macro': metrics['f1_macro'],
                    'std_f1_macro': 0.0,
                    'mean_auc': metrics['auc'],
                    'std_auc': 0.0
                }
            }

    all_results = []
    all_metrics = []

    for i, seed in enumerate(tqdm(seeds, desc=f"{model_name} seeds")):
        print(f"\nRunning seed {i+1}/{len(seeds)}: {seed}")
        try:
            metrics = run_single_experiment(
                model_name, config,
                train_loader, val_loader, test_loader, seed
            )

            all_results.append({'seed': seed, 'metrics': metrics})
            all_metrics.append(metrics)

            if is_regression:
                print(f"   Seed {seed} completed - MSE: {metrics['mse']:.4f}, R2: {metrics['r2']:.4f}")
            else:
                print(f"   Seed {seed} completed - AUC: {metrics['auc']:.4f}")

        except Exception as e:
            print(f"   Seed {seed} failed: {e}")
            continue

    if not all_metrics:
        return {'model_name': model_name, 'error': 'All seeds failed'}
    if is_regression:
        mses = [m['mse'] for m in all_metrics]
        rmses = [m['rmse'] for m in all_metrics]
        maes = [m['mae'] for m in all_metrics]
        r2s = [m['r2'] for m in all_metrics]

        statistical_results = {
            'mse': {'mean': np.mean(mses), 'std': np.std(mses), 'min': np.min(mses), 'max': np.max(mses)},
            'rmse': {'mean': np.mean(rmses), 'std': np.std(rmses), 'min': np.min(rmses), 'max': np.max(rmses)},
            'mae': {'mean': np.mean(maes), 'std': np.std(maes), 'min': np.min(maes), 'max': np.max(maes)},
            'r2': {'mean': np.mean(r2s), 'std': np.std(r2s), 'min': np.min(r2s), 'max': np.max(r2s)}
        }

        print(f"\n{'-'*60}")
        print(f"{model_name} Statistical Results ({task}):")
        print(f"  MSE: {statistical_results['mse']['mean']:.4f} ± {statistical_results['mse']['std']:.4f}")
        print(f"  RMSE: {statistical_results['rmse']['mean']:.4f} ± {statistical_results['rmse']['std']:.4f}")
        print(f"  MAE: {statistical_results['mae']['mean']:.4f} ± {statistical_results['mae']['std']:.4f}")
        print(f"  R2: {statistical_results['r2']['mean']:.4f} ± {statistical_results['r2']['std']:.4f}")
        print(f"{'-'*60}")

        return {
            'model_name': model_name,
            'num_seeds': len(seeds),
            'seeds_used': seeds[:len(all_results)],
            'statistical_results': statistical_results,
            'individual_results': all_results,
            'summary': {
                'mean_mse': statistical_results['mse']['mean'],
                'std_mse': statistical_results['mse']['std'],
                'mean_rmse': statistical_results['rmse']['mean'],
                'std_rmse': statistical_results['rmse']['std'],
                'mean_mae': statistical_results['mae']['mean'],
                'std_mae': statistical_results['mae']['std'],
                'mean_r2': statistical_results['r2']['mean'],
                'std_r2': statistical_results['r2']['std'],
            }
        }
    else:
        aucs = [m['auc'] for m in all_metrics]
        accs = [m['accuracy'] for m in all_metrics]
        f1s = [m['f1_macro'] for m in all_metrics]
        auprs = [m.get('aupr', 0.0) for m in all_metrics]

        statistical_results = {
            'auc': {'mean': np.mean(aucs), 'std': np.std(aucs), 'min': np.min(aucs), 'max': np.max(aucs)},
            'accuracy': {'mean': np.mean(accs), 'std': np.std(accs), 'min': np.min(accs), 'max': np.max(accs)},
            'f1_macro': {'mean': np.mean(f1s), 'std': np.std(f1s), 'min': np.min(f1s), 'max': np.max(f1s)},
            'aupr': {'mean': np.mean(auprs), 'std': np.std(auprs), 'min': np.min(auprs), 'max': np.max(auprs)}
        }

        print(f"\n{'-'*60}")
        print(f"{model_name} Statistical Results:")
        print(f"  AUC: {statistical_results['auc']['mean']:.4f} ± {statistical_results['auc']['std']:.4f}")
        print(f"  AUPR: {statistical_results['aupr']['mean']:.4f} ± {statistical_results['aupr']['std']:.4f}")
        print(f"  Accuracy: {statistical_results['accuracy']['mean']:.4f} ± {statistical_results['accuracy']['std']:.4f}")
        print(f"  F1 (Macro): {statistical_results['f1_macro']['mean']:.4f} ± {statistical_results['f1_macro']['std']:.4f}")
        print(f"{'-'*60}")

        return {
            'model_name': model_name,
            'num_seeds': len(seeds),
            'seeds_used': seeds[:len(all_results)],
            'statistical_results': statistical_results,
            'individual_results': all_results,
            'summary': {
                'mean_accuracy': statistical_results['accuracy']['mean'],
                'std_accuracy': statistical_results['accuracy']['std'],
                'mean_f1_macro': statistical_results['f1_macro']['mean'],
                'std_f1_macro': statistical_results['f1_macro']['std'],
                'mean_auc': statistical_results['auc']['mean'],
                'std_auc': statistical_results['auc']['std'],
                'mean_aupr': statistical_results['aupr']['mean'],
                'std_aupr': statistical_results['aupr']['std'],
            }
        }

MODEL_DISPLAY_NAMES = {

}


def main():
    parser = argparse.ArgumentParser(description='P12 (PhysioNet-2012) Baseline Experiments')

    parser.add_argument('--experiments', nargs='+',
                       type=str, default=None,
                       help='Experiments to run. Use "all" for all models, "baselines" for baseline models only, '
                            '"ours" for MINT only, or specify model names.')

    parser.add_argument('--task', type=str, default='sofa_regression',
                       choices=['saps1_regression', 'sofa_regression', 'los_regression', 'death_classification'],
                       help='Task type: "saps1_regression" (default), "sofa_regression", "los_regression", "death_classification"')

    parser.add_argument('--data_dir', type=str, default='dataset/P12',
                       help='P12 data directory')
    parser.add_argument('--max_len', type=int, default=48, help='Maximum time steps (hours)')

    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')

    parser.add_argument('--use_multiple_seeds', action='store_true', default=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 2025])
    parser.add_argument('--single_seed', type=int, default=None)

    parser.add_argument('--results_dir', type=str, default=None,
                       help='Results directory (default: ./results_p12)')

    args = parser.parse_args()

    if args.results_dir is None:
        args.results_dir = './results_p12'

    os.makedirs(args.results_dir, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    all_models = get_all_model_names()
    baseline_models = get_baseline_model_names()

    if args.experiments is None:
        experiments_to_run = all_models
    elif 'all' in args.experiments:
        experiments_to_run = all_models
    elif 'baselines' in args.experiments:
        experiments_to_run = baseline_models
    else:
        experiments_to_run = [e for e in args.experiments if e in all_models]

    print(f"\nModels to run: {experiments_to_run}")
    
    print("Loading P12 (PhysioNet-2012) data...")
    train_loader, val_loader, test_loader, meta = create_p12_data_loaders(config)

    if train_loader is None:
        print("Data loading failed")
        return

    print(f"\nData loaded successfully")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")

    sample_batch = next(iter(train_loader))
   
    n_ts_features = meta.get('n_ts_features', 33)  
    actual_input_dim = n_ts_features
    actual_seq_len = sample_batch['data'].shape[1]
    config['input_dim'] = actual_input_dim
    config['seq_len'] = actual_seq_len
    config['n_ts_features'] = n_ts_features  

    print(f"Input dimension: {actual_input_dim}")
    print(f"Sequence length: {actual_seq_len}")
    print(f"Number of classes: {meta.get('n_classes', 2)}")

    config['meta'] = meta
    config['hidden_dim'] = args.hidden_dim
    config['num_layers'] = 4
    config['d_model'] = args.hidden_dim
    config['nhead'] = 8
    config['dropout'] = args.dropout
    config['model_cfg'] = {}

    results = {}
    start_time = time.time()

    for exp_name in tqdm(experiments_to_run, desc="All experiments"):
        exp_start_time = time.time()

        metrics = run_multiple_seeds_experiment(
            exp_name, config,
            train_loader, val_loader, test_loader
        )

        exp_time = time.time() - exp_start_time
        display_name = MODEL_DISPLAY_NAMES.get(exp_name, exp_name.upper())
        print(f"{display_name} completed in {exp_time:.2f}s")

        results[exp_name] = metrics

    total_time = time.time() - start_time
    print(f"\nTotal experiment time: {total_time:.2f}s")

    is_regression = (args.task != 'death_classification')
    task_display_name = {
        'saps1_regression': 'SAPS-I Regression',
        'sofa_regression': 'SOFA Regression',
        'los_regression': 'Length of Stay Regression',
        'death_classification': 'Death Classification'
    }.get(args.task, args.task)

    if results:
        print(f"\n{'='*80}")
        print(f"Final Results Summary - P12 (PhysioNet-2012) - {task_display_name}")
        print(f"{'='*80}")

        if is_regression:
            print(f"\n{'Model':<20} {'MSE':>12} {'RMSE':>12} {'MAE':>12} {'R2':>12}")
            print("-" * 72)

            sorted_results = sorted(results.items(),
                                   key=lambda x: x[1]['summary'].get('mean_mse', float('inf')),
                                   reverse=False)

            for model_name, result in sorted_results:
                if 'summary' in result:
                    summary = result['summary']
                    display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name.upper())
                    mse = f"{summary.get('mean_mse', 0):.4f} ± {summary.get('std_mse', 0):.4f}"
                    rmse = f"{summary.get('mean_rmse', 0):.4f} ± {summary.get('std_rmse', 0):.4f}"
                    mae = f"{summary.get('mean_mae', 0):.4f} ± {summary.get('std_mae', 0):.4f}"
                    r2 = f"{summary.get('mean_r2', 0):.4f} ± {summary.get('std_r2', 0):.4f}"
                    print(f"{display_name:<20} {mse:>12} {rmse:>12} {mae:>12} {r2:>12}")

            print("-" * 72)

            results_file = os.path.join(args.results_dir, f'p12_results_{args.task}.json')
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

            csv_file = os.path.join(args.results_dir, f'p12_results_{args.task}.csv')
            with open(csv_file, 'w', encoding='utf-8') as f:
                f.write("Model,MSE_mean,MSE_std,RMSE_mean,RMSE_std,MAE_mean,MAE_std,R2_mean,R2_std\n")
                for model_name, result in sorted_results:
                    if 'summary' in result:
                        summary = result['summary']
                        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name.upper())
                        f.write(f"{display_name},"
                               f"{summary.get('mean_mse', 0):.4f},"
                               f"{summary.get('std_mse', 0):.4f},"
                               f"{summary.get('mean_rmse', 0):.4f},"
                               f"{summary.get('std_rmse', 0):.4f},"
                               f"{summary.get('mean_mae', 0):.4f},"
                               f"{summary.get('std_mae', 0):.4f},"
                               f"{summary.get('mean_r2', 0):.4f},"
                               f"{summary.get('std_r2', 0):.4f}\n")
        else:
            print(f"\n{'Model':<20} {'AUC':>10} {'AUPR':>10} {'Acc':>10} {'F1 (Macro)':>12}")
            print("-" * 70)

            sorted_results = sorted(results.items(),
                                   key=lambda x: x[1]['summary'].get('mean_auc', 0),
                                   reverse=True)

            for model_name, result in sorted_results:
                if 'summary' in result:
                    summary = result['summary']
                    display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name.upper())
                    auc = f"{summary.get('mean_auc', 0):.4f} ± {summary.get('std_auc', 0):.4f}"
                    aupr = f"{summary.get('mean_aupr', 0):.4f} ± {summary.get('std_aupr', 0):.4f}"
                    acc = f"{summary.get('mean_accuracy', 0):.4f} ± {summary.get('std_accuracy', 0):.4f}"
                    f1 = f"{summary.get('mean_f1_macro', 0):.4f} ± {summary.get('std_f1_macro', 0):.4f}"
                    print(f"{display_name:<20} {auc:>10} {aupr:>10} {acc:>10} {f1:>12}")

            print("-" * 70)
            results_file = os.path.join(args.results_dir, f'p12_results_{args.task}.json')
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
            csv_file = os.path.join(args.results_dir, f'p12_results_{args.task}.csv')
            with open(csv_file, 'w', encoding='utf-8') as f:
                f.write("Model,AUC_mean,AUC_std,AUPR_mean,AUPR_std,Acc_mean,Acc_std,F1_mean,F1_std\n")
                for model_name, result in sorted_results:
                    if 'summary' in result:
                        summary = result['summary']
                        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name.upper())
                        f.write(f"{display_name},"
                               f"{summary.get('mean_auc', 0):.4f},"
                               f"{summary.get('std_auc', 0):.4f},"
                               f"{summary.get('mean_aupr', 0):.4f},"
                               f"{summary.get('std_aupr', 0):.4f},"
                               f"{summary.get('mean_accuracy', 0):.4f},"
                               f"{summary.get('std_accuracy', 0):.4f},"
                               f"{summary.get('mean_f1_macro', 0):.4f},"
                               f"{summary.get('std_f1_macro', 0):.4f}\n")

if __name__ == "__main__":
    main()
