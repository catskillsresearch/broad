import torch

def soft_rank(tensor, regularization_strength=0.45):
    """
    Compute soft ranks using a differentiable approximation.
    
    Args:
        tensor: Input tensor of shape (N,)
        regularization_strength: Controls smoothness of the approximation
    
    Returns:
        Soft ranks tensor of shape (N,)
    """
    diff = tensor.unsqueeze(-1) - tensor.unsqueeze(-2)  # [batch, N, N]
    soft_ranks = torch.sigmoid(diff / regularization_strength).sum(dim=-1)  # [batch, N]
    return soft_ranks