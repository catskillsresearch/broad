import numpy as np
from scipy.stats import rankdata

def hard_spearman_validation(y_pred, y_true):
    cell_count = len(y_true)
    weight_on_cells = np.ones(cell_count) / cell_count
    rank_A = rankdata(y_true, axis=1)
    rank_B = rankdata(y_pred, axis=1)
    corrs_cell = (
        np.multiply(rank_A - np.mean(rank_A, axis=1, keepdims=True), rank_B - np.mean(rank_B, axis=1, keepdims=True)).mean(axis=1)
        / (np.std(rank_A, axis=1) * np.std(rank_B, axis=1))
    )
    corrs_cell[np.isnan(corrs_cell)] = 0
    return np.sum(weight_on_cells * corrs_cell)

if __name__=="__main__":
    # Example usage
    y_pred = np.random.rand(10, 5)  # Predictions
    y_true = np.random.rand(10, 5)  # Ground truth
    validation_spearman = hard_spearman_validation(y_pred, y_true)
    print(validation_spearman)