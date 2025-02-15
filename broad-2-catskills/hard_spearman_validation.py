import torch
import numpy as np
from scipy.stats import rankdata

def hard_spearman_validation(y_pred_np, y_true_np):

    cell_count = len(y_true_np)
    weight_on_cells = np.ones(cell_count) / cell_count
    
    # Ranking implementation remains identical to original
    rank_A = rankdata(y_true_np, axis=1)
    rank_B = rankdata(y_pred_np, axis=1)
    
    # Original correlation calculation preserved
    mean_A = np.mean(rank_A, axis=1, keepdims=True)
    mean_B = np.mean(rank_B, axis=1, keepdims=True)
    
    numerator = np.multiply(rank_A - mean_A, rank_B - mean_B).mean(axis=1)
    denominator = np.std(rank_A, axis=1) * np.std(rank_B, axis=1)
    
    corrs_cell = numerator / denominator
    corrs_cell = np.nan_to_num(corrs_cell, 0)  # Safer NaN handling

    weighted = weight_on_cells * corrs_cell

    # Return as torch tensor to maintain device compatibility
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.tensor(
        np.sum(weighted),
        device=device  # Maintain original device context
    )