import torch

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