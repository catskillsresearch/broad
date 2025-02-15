from soft_sort import soft_sort

def differentiable_spearmanr(X, Y, regularization_strength=1.0):
    """Batched differentiable Spearman correlation using soft sorting.
    
    Args:
        X, Y: Input tensors of shape (M, N)
        regularization_strength: Controls ranking precision
        
    Returns:
        Correlation coefficients tensor of shape (M,)
    """
    # Batch-friendly rank computation
    ranks_X = soft_sort(X, regularization_strength)  # (M, N)
    ranks_Y = soft_sort(Y, regularization_strength)  # (M, N)
    
    # Compute Pearson correlation between paired ranks
    mean_X = ranks_X.mean(dim=-1, keepdim=True)
    mean_Y = ranks_Y.mean(dim=-1, keepdim=True)
    
    cov = ((ranks_X - mean_X) * (ranks_Y - mean_Y)).mean(dim=-1)
    std_X = (ranks_X - mean_X).square().mean(dim=-1).sqrt()
    std_Y = (ranks_Y - mean_Y).square().mean(dim=-1).sqrt()
    
    return cov / (std_X * std_Y + 1e-6)

def soft_spearman_correlation(X, Y, regularization_strength):
    return differentiable_spearmanr(X, Y, regularization_strength).mean()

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

    scorr = soft_spearman_correlation(X, Y, regularization_strength=0.1)
    print("Soft Spearman", scorr)

    from soft_spearman_validation import soft_spearman_validation
    sval = soft_spearman_validation(X, Y, regularization_strength=0.1)
    print("Soft Spearman Validation", sval)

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
        print("soft", corr, "hard", hcorr)
