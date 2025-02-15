import torch
from soft_rank import soft_rank

def soft_spearman_validation(y_pred, y_true, regularization_strength=0.45):
    """
    Optimized differentiable Spearman correlation with:
    - Mixed precision support
    - Fused tensor operations
    - Memory-efficient computation
    
    Args:
        y_pred: Predicted tensor of shape (B, N)
        y_true: Ground truth tensor of shape (B, N)
        regularization_strength: Ranking softness control
    
    Returns:
        Batch-averaged Spearman correlation scalar
    """
    with torch.cuda.amp.autocast(enabled=y_pred.is_cuda):
        # Compute ranks with automatic mixed precision
        ranks_pred = soft_rank(y_pred, regularization_strength)
        ranks_true = soft_rank(y_true, regularization_strength)
        
        # Fused mean-centering and standardization
        mean_pred, mean_true = ranks_pred.mean(dim=1), ranks_true.mean(dim=1)
        centered_pred = ranks_pred - mean_pred.unsqueeze(-1)
        centered_true = ranks_true - mean_true.unsqueeze(-1)
        
        # Numerically stable covariance and std computation
        cov = (centered_pred * centered_true).mean(dim=1)
        std_pred = centered_pred.square().mean(dim=1).sqrt()
        std_true = centered_true.square().mean(dim=1).sqrt()
        
        # Clamp to prevent division by zero
        spearman = cov / (std_pred * std_true + 1e-7)
    
    return spearman.mean()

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
