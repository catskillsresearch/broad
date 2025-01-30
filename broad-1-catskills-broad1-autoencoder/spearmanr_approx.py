import torch
import torchsort

def spearmanr_approx(X, Y, regularization_strength=0.5):
    """ 
    Differentiable approximation of Spearman's rank correlation for each row.
    
    Args:
        X, Y: Input tensors of shape (M, N).
        regularization_strength: Controls softness of ranking (higher is more relaxed).
    
    Returns:
        A tensor of shape (M,) containing the Spearman correlation coefficients for each row.

    Authors:
        https://chatgpt.com/share/679b64fc-dd94-8006-b1ef-7ba628c80386
        https://copilot.microsoft.com/chats/xGjeG63rNHk63A6LpK3Ug
    """
    # Convert inputs to float tensors
    X, Y = X.float(), Y.float()
    
    # Compute soft ranks
    ranks_X = torchsort.soft_rank(X, regularization_strength=regularization_strength)
    ranks_Y = torchsort.soft_rank(Y, regularization_strength=regularization_strength)
    
    # Compute Pearson correlation on soft ranks for each row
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