def soft_spearman_validation(y_pred, y_true, regularization_strength=0.45):
    """
    Differentiable approximation of Spearman's rank correlation for a batch.

    Args:
        y_pred: Predicted tensor of shape (batch_size, num_features)
        y_true: Ground truth tensor of shape (batch_size, num_features)
        regularization_strength: Controls softness of ranking (higher is more relaxed)

    Returns:
        A scalar representing the batchwise Spearman correlation.
    """
    ranks_pred = soft_rank(y_pred, regularization_strength)
    ranks_true = soft_rank(y_true, regularization_strength)
    
    # Compute mean and standard deviation for ranks (per-sample)
    mean_pred = ranks_pred.mean(dim=1, keepdim=True)
    mean_true = ranks_true.mean(dim=1, keepdim=True)
    std_pred = ranks_pred.std(dim=1, unbiased=False, keepdim=True)
    std_true = ranks_true.std(dim=1, unbiased=False, keepdim=True)
    
    # Compute covariance and Spearman correlation per sample
    cov = ((ranks_pred - mean_pred) * (ranks_true - mean_true)).mean(dim=1)
    spearman_per_sample = cov / (std_pred.squeeze() * std_true.squeeze() + 1e-4)

    # Average across the batch to match `hard_spearman_validation` aggregation
    return spearman_per_sample.mean()