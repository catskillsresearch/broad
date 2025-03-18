import torch
from soft_rank import soft_rank

def soft_spearman_validation(y_pred, y_true, regularization_strength):
    """
    Calculate soft Spearman correlation with ultra memory efficient implementation.
    """
    # Get ranks using double-chunked implementation
    ranks_pred = soft_rank(y_pred, regularization_strength)
    ranks_true = soft_rank(y_true, regularization_strength)
    
    # Calculate correlation in batch chunks to save memory
    batch_size = y_pred.shape[0]
    batch_chunk_size = batch_size
    total_correlation = 0
    
    for i in range(0, batch_size, batch_chunk_size):
        chunk_end = min(i + batch_chunk_size, batch_size)
        rp = ranks_pred[i:chunk_end]
        rt = ranks_true[i:chunk_end]
        
        pred_mean = rp.mean(dim=-1, keepdim=True)
        true_mean = rt.mean(dim=-1, keepdim=True)
        
        covariance = ((rp - pred_mean) * (rt - true_mean)).sum(dim=-1)
        pred_std = torch.sqrt(((rp - pred_mean) ** 2).sum(dim=-1) + 1e-8)
        true_std = torch.sqrt(((rt - true_mean) ** 2).sum(dim=-1) + 1e-8)
        
        total_correlation += (covariance / (pred_std * true_std)).sum()
    
    return total_correlation / batch_size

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
