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

if __name__ == "__main__":
    from scipy.stats import spearmanr
    X = torch.tensor([[1.0, 2, 3, 4, 5]])
    Y = torch.tensor([[1.0, 4, 2, 5, 3]])
    
    # Let me verify:
    # Rank differences d: [0, -2, 1, -1, 2]
    # d² = [0, 4, 1, 1, 4]
    # Σd² = 10 ✓
    
    correlation, _ = spearmanr(X[0], Y[0])
    print(f"Spearman correlation: {correlation}")

    for x in [0.1, 0.2, 0.5, 1]:
        rho_approx = differentiable_spearmanr(X, Y, regularization_strength=x)
        print("soft", x, rho_approx)

    X = torch.randn(2, 5, requires_grad=True)
    Y = torch.randn(2, 5, requires_grad=True)
    for x in [0.1, 0.2, 0.5, 1]:
        corr = differentiable_spearmanr(X, Y, regularization_strength=x)
        loss = corr.mean()
        loss.backward()  # This should work without errors
        print(x, X.grad)  # Should show non-zero gradients