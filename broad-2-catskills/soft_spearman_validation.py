from soft_rank import soft_rank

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

if __name__ == "__main__":
    import torch
    from scipy.stats import spearmanr
    import numpy as np
    X = torch.tensor([[1.0, 2, 3, 4, 5], [1.0, 4, 2, 5, 3]])
    Y = torch.tensor([[1.0, 4, 2, 5, 3], [1.0, 2, 3, 4, 5]])
    
    # Let me verify:
    # Rank differences d: [0, -2, 1, -1, 2]
    # d² = [0, 4, 1, 1, 4]
    # Σd² = 10 ✓
    
    rho = np.mean([spearmanr(X[0], Y[0]).statistic, spearmanr(X[1], Y[1]).statistic])
    print(f"Spearman correlation: {rho}")

    from hard_spearman_validation import hard_spearman_validation
    hcorr = hard_spearman_validation(X, Y)
    print("Hard Spearman", hcorr)

    from soft_spearman_validation import soft_spearman_validation
    sval = soft_spearman_validation(X, Y, regularization_strength=0.1)
    print("Soft Spearman", sval)

    for x in [0.1, 0.2, 0.5, 1]:
        rho_approx = soft_spearman_validation(X, Y, regularization_strength=x)
        print("reg_strength", x, "soft spearman", rho_approx)
    
    X = torch.randn(2, 5, requires_grad=True)
    Y = torch.randn(2, 5, requires_grad=True)
    for x in [0.1, 0.2, 0.5, 1]:
        corr = soft_spearman_validation(X, Y, regularization_strength=x)
        loss = corr.mean()
        loss.backward()  # This should work without errors
        print(x, X.grad)  # Should show non-zero gradients
    for x in [0.1, 0.2, 0.5, 1]:
        corr = soft_spearman_validation(X, Y, regularization_strength=x)
        hcorr = hard_spearman_validation(X.detach(), Y.detach())
        print(x, "soft", corr, "hard", hcorr)
