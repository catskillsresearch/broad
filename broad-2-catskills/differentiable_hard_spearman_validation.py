import torch

def differentiable_hard_spearman_validation(y_hat, y):
    # Rank genes within samples (dim=1)
    y_rank = torch.argsort(torch.argsort(y, dim=1), dim=1).float()
    y_hat_rank = torch.argsort(torch.argsort(y_hat, dim=1), dim=1).float()
    
    # Straight-through estimator preserves gradients
    y_hat_rank = y_hat_rank + (y_hat - y_hat.detach())
    
    # Center ranks per sample
    y_centered = y_rank - y_rank.mean(dim=1, keepdim=True)
    y_hat_centered = y_hat_rank - y_hat_rank.mean(dim=1, keepdim=True)
    
    # Compute covariance and sum of squares directly
    covariance = (y_centered * y_hat_centered).sum(dim=1)
    sum_sq_y = (y_centered ** 2).sum(dim=1)
    sum_sq_y_hat = (y_hat_centered ** 2).sum(dim=1)
    
    # Calculate correlation with numerical stability
    spearman = covariance / (torch.sqrt(sum_sq_y * sum_sq_y_hat) + 1e-6)
    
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

    sval = differentiable_hard_spearman_validation(X, Y)
    print("Differentiable Hard Spearman", sval)
   
    X = torch.randn(2, 5, requires_grad=True)
    Y = torch.randn(2, 5, requires_grad=True)
    corr = differentiable_hard_spearman_validation(X, Y)
    loss = corr.mean()
    loss.backward()  # This should work without errors
    print(X.grad)  # Should show non-zero gradients

    # Increasing gene0's prediction should improve correlation
    y_hat = torch.tensor([[1.1, 2, 3, 4, 5],  # Slightly boosted gene0
                    [1.0, 4, 2, 5, 3]], requires_grad=True)
    corr = differentiable_hard_spearman_validation(y_hat, Y)
    corr.backward()
    print(y_hat.grad[0,0])  # Should be positive
