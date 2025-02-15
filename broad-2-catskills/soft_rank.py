import torch

def soft_rank(tensor, regularization_strength=0.45):
    """
    Optimized soft ranking with memory-efficient computation.
    
    Args:
        tensor: Input tensor of shape (batch_size, num_features)
        regularization_strength: Smoothness control (higher = softer ranks)
    
    Returns:
        Soft ranks tensor of shape (batch_size, num_features)
    """
    # Matrix optimization using broadcasting instead of explicit expansion
    scaled = tensor / regularization_strength
    pairwise_diff = scaled.unsqueeze(-1) - scaled.unsqueeze(-2)  # [B, N, N]
    return torch.sigmoid(pairwise_diff).sum(dim=-1)  # [B, N]