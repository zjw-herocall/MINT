import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    f1_score, precision_score, recall_score, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score
)


def evaluate_pytorch_model(model, loader, device, is_regression: bool = True) -> Dict[str, float]:
    model.eval()
    model = model.to(device)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            data = batch['data'].to(device)
            labels = batch['label'].to(device)
            masks = batch['mask'].to(device)
            timestamps = batch['timestamps'].to(device)

            outputs = model(data, masks, timestamps)

            if is_regression:
                prediction = outputs['prediction']
                preds_np = prediction.cpu().numpy()
                all_preds.extend(preds_np)
            else:
                logits = outputs['logits']
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                all_preds.extend(preds.cpu().numpy())

            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    metrics = {}

    if is_regression:
        metrics['mse'] = mean_squared_error(all_labels, all_preds)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['mae'] = mean_absolute_error(all_labels, all_preds)
        metrics['r2'] = r2_score(all_labels, all_preds)

        if len(set(all_labels)) > 1:
            metrics['pred_label_corr'] = np.corrcoef(all_preds, all_labels)[0, 1]
    else:
        all_probs = []
        with torch.no_grad():
            for batch in loader:
                data = batch['data'].to(device)
                masks = batch['mask'].to(device)
                timestamps = batch['timestamps'].to(device)
                outputs = model(data, masks, timestamps)
                logits = outputs['logits']
                probs = torch.softmax(logits, dim=1)
                all_probs.extend(probs[:, 1].cpu().numpy())

        all_probs = np.array(all_probs)

        metrics['accuracy'] = accuracy_score(all_labels, all_preds)

        # F1 Score
        metrics['f1_macro'] = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        metrics['f1_weighted'] = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        metrics['f1_binary'] = f1_score(all_labels, all_preds, average='binary', pos_label=1, zero_division=0)

        # Precision & Recall
        metrics['precision_macro'] = precision_score(all_labels, all_preds, average='macro', zero_division=0)
        metrics['recall_macro'] = recall_score(all_labels, all_preds, average='macro', zero_division=0)

        # AUC & AUPR
        if len(set(all_labels)) > 1:
            try:
                metrics['auc'] = roc_auc_score(all_labels, all_probs)
            except:
                metrics['auc'] = 0.0
            try:
                metrics['aupr'] = average_precision_score(all_labels, all_probs)
            except:
                metrics['aupr'] = 0.0
        else:
            metrics['auc'] = 0.0
            metrics['aupr'] = 0.0

        # Confusion Matrix
        cm = confusion_matrix(all_labels, all_preds)
        metrics['confusion_matrix'] = cm.tolist()

        # Specificity (for binary classification)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return metrics


def evaluate_sklearn_model(model, loader, is_regression: bool = True) -> Dict[str, float]:
    all_data = []
    all_labels = []

    for batch in loader:
        all_data.append(batch['data'].numpy())
        all_labels.append(batch['label'].numpy())

    X = np.concatenate(all_data, axis=0)
    y_true = np.concatenate(all_labels, axis=0)

    y_pred = model.predict(X)

    metrics = {}

    if is_regression:
        metrics['mse'] = mean_squared_error(y_true, y_pred)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['mae'] = mean_absolute_error(y_true, y_pred)
        metrics['r2'] = r2_score(y_true, y_pred)

        if len(set(y_true)) > 1:
            metrics['pred_label_corr'] = np.corrcoef(y_pred, y_true)[0, 1]
    else:
        if hasattr(model, 'predict_proba'):
            y_probs = model.predict_proba(X)
            if y_probs.shape[1] == 2:
                y_probs = y_probs[:, 1]
        else:
            y_probs = y_pred.astype(float)

        y_pred_int = y_pred.astype(int)
        y_true_int = y_true.astype(int)

        metrics['accuracy'] = accuracy_score(y_true_int, y_pred_int)
        metrics['f1_macro'] = f1_score(y_true_int, y_pred_int, average='macro', zero_division=0)
        metrics['f1_weighted'] = f1_score(y_true_int, y_pred_int, average='weighted', zero_division=0)
        metrics['f1_binary'] = f1_score(y_true_int, y_pred_int, average='binary', pos_label=1, zero_division=0)

        metrics['precision_macro'] = precision_score(y_true_int, y_pred_int, average='macro', zero_division=0)
        metrics['recall_macro'] = recall_score(y_true_int, y_pred_int, average='macro', zero_division=0)

        if len(set(y_true_int)) > 1:
            try:
                metrics['auc'] = roc_auc_score(y_true_int, y_probs)
            except:
                metrics['auc'] = 0.0
            try:
                metrics['aupr'] = average_precision_score(y_true_int, y_probs)
            except:
                metrics['aupr'] = 0.0
        else:
            metrics['auc'] = 0.0
            metrics['aupr'] = 0.0

        cm = confusion_matrix(y_true_int, y_pred_int)
        metrics['confusion_matrix'] = cm.tolist()

        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return metrics

