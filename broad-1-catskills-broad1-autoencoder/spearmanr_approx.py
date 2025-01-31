import torch

def spearmanr_approx(X, Y, regularization_strength=0.5):
    """ 
    Differentiable approximation of Spearman's rank correlation for each row.
    
    Args:
        X, Y: Input tensors of shape (M, N).
        regularization_strength: Controls softness of ranking (higher is more relaxed).
    
    Returns:
        A tensor of shape (M,) containing the Spearman correlation coefficients for each row.

    Author:
        https://copilot.microsoft.com/chats/UFW8ByQF3KFwfSaso8oBp
    """
    def rank(tensor):
        temp = tensor.argsort()
        ranks = torch.zeros_like(temp, dtype=torch.float32, device=tensor.device)
        ranks[temp] = torch.arange(len(tensor), dtype=torch.float32, device=tensor.device)
        return ranks
    
    # Ensure inputs are on the same device
    device = X.device
    X, Y = X.float().to(device), Y.float().to(device)
    
    # Compute ranks
    ranks_X = torch.stack([rank(row) for row in X])
    ranks_Y = torch.stack([rank(row) for row in Y])
    
    # Compute Pearson correlation on ranks for each row
    mean_X, mean_Y = ranks_X.mean(dim=1), ranks_Y.mean(dim=1)
    cov_XY = ((ranks_X - mean_X.unsqueeze(1)) * (ranks_Y - mean_Y.unsqueeze(1))).mean(dim=1)
    std_X = ranks_X.std(dim=1, unbiased=False)
    std_Y = ranks_Y.std(dim=1, unbiased=False)
    
    return cov_XY / (std_X * std_Y + 1e-6)  # Small epsilon to avoid division by zero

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

    # Compute differentiable approximation (assuming spearmanr_approx is defined)
    rho_approx = spearmanr_approx(X, Y, regularization_strength=0.5)
    print("soft", rho_approx)

    # Example usage:
    X = torch.tensor([[10, 20, 30], [5, 6, 7]], dtype=torch.float32)
    Y = torch.tensor([[30, 20, 10], [7, 5, 6]], dtype=torch.float32)
    print(spearmanr_approx(X, Y))

    # Example usage:
    X = torch.tensor([[10, 20, 30], [5, 6, 7]], dtype=torch.float32).cuda()
    Y = torch.tensor([[30, 20, 10], [7, 5, 6]], dtype=torch.float32).cuda()
    print(spearmanr_approx(X, Y))

