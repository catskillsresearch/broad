import torch

# https://claude.ai/chat/7f90c7d3-5e45-4f1b-a13f-4ba124300e4e

def soft_rank(tensor, regularization_strength=1.0):
    """
    Compute soft ranks using a differentiable approximation.
    
    Args:
        tensor: Input tensor of shape (N,)
        regularization_strength: Controls smoothness of the approximation
    
    Returns:
        Soft ranks tensor of shape (N,)
    """
    N = tensor.shape[-1]
    # Compute pairwise differences
    diff = tensor.unsqueeze(-2) - tensor.unsqueeze(-1)  # Shape: (..., N, N)
    
    # Apply smooth approximation of step function
    soft_compare = torch.sigmoid(diff / regularization_strength)
    
    # Sum over comparisons to get approximate ranks (starts from 0)
    soft_ranks = soft_compare.sum(dim=-1)
    
    return soft_ranks

def differentiable_spearmanr(X, Y, regularization_strength=1.0):
    """
    Differentiable approximation of Spearman's rank correlation for each row.
    
    Args:
        X, Y: Input tensors of shape (M, N)
        regularization_strength: Controls softness of ranking (higher is more relaxed)
    
    Returns:
        A tensor of shape (M,) containing the Spearman correlation coefficients
    """
    # Ensure inputs are on the same device and type
    device = X.device
    X, Y = X.float().to(device), Y.float().to(device)
    
    # Compute soft ranks for each row
    ranks_X = torch.stack([soft_rank(row, regularization_strength) for row in X])
    ranks_Y = torch.stack([soft_rank(row, regularization_strength) for row in Y])
    
    # Compute Pearson correlation on soft ranks
    mean_X, mean_Y = ranks_X.mean(dim=1), ranks_Y.mean(dim=1)
    cov_XY = ((ranks_X - mean_X.unsqueeze(1)) * (ranks_Y - mean_Y.unsqueeze(1))).mean(dim=1)
    std_X = ranks_X.std(dim=1, unbiased=False)
    std_Y = ranks_Y.std(dim=1, unbiased=False)
    
    return cov_XY / (std_X * std_Y + 1e-6)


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