"""
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- Spearman's Rank Correlation (ρ)
- Quadratic Weighted Kappa (QWK)
- Concordance Correlation Coefficient (CCC)
"""

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, mean_squared_error


def calculate_spearman_correlation(y_true, y_pred):
    rho, p_value = spearmanr(y_true, y_pred)
    return rho, p_value


def calculate_quadratic_weighted_kappa(y_true, y_pred, min_rating=0, max_rating=12):
    y_true_int = np.round(y_true).astype(int)
    y_pred_int = np.round(y_pred).astype(int)

    y_true_int = np.clip(y_true_int, min_rating, max_rating)
    y_pred_int = np.clip(y_pred_int, min_rating, max_rating)

    qwk = cohen_kappa_score(y_true_int, y_pred_int, weights='quadratic')
    
    return qwk


def calculate_ccc(y_true, y_pred):
 
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)

    var_true = np.var(y_true)
    var_pred = np.var(y_pred)

    covariance = np.mean((y_true - mean_true) * (y_pred - mean_pred))

    numerator = 2 * covariance
    denominator = var_true + var_pred + (mean_true - mean_pred) ** 2
    
    ccc = numerator / denominator if denominator != 0 else 0.0
    
    return ccc


def calculate_all_metrics(y_true, y_pred, min_rating=0, max_rating=12):

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    rho, p_value = calculate_spearman_correlation(y_true, y_pred)
    qwk = calculate_quadratic_weighted_kappa(y_true, y_pred, min_rating, max_rating)
    ccc = calculate_ccc(y_true, y_pred)
    
    metrics = {
        'MAE': mae,
        'RMSE': rmse,
        'Spearman_rho': rho,
        'Spearman_p': p_value,
        'QWK': qwk,
        'CCC': ccc
    }
    
    return metrics


if __name__ == '__main__':
    metrics = calculate_all_metrics(y_true, y_pred)
 