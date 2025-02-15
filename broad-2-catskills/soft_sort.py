import torch

def soft_sort(tensor, regularization_strength=1.0):
    """Differentiable sorting using relaxed permutation matrices.
    
    Args:
        tensor: Input tensor of shape (..., N)
        regularization_strength: Controls sorting sharpness
        
    Returns:
        Soft ranks tensor of shape (..., N)
    """
    # Create pairwise comparison matrix
    pairwise_diff = tensor.unsqueeze(-1) - tensor.unsqueeze(-2)  # (..., N, N)
    
    # Create relaxed permutation matrix using negative L1 distances
    permutation_weights = -torch.abs(pairwise_diff) / regularization_strength
    
    # Row-wise softmax for stochastic ordering
    permutation_matrix = torch.softmax(permutation_weights, dim=-1)  # (..., N, N)
    
    # Convert to expected ranks (0 to N-1)
    ranks = permutation_matrix @ torch.arange(tensor.size(-1), 
                                            device=tensor.device,
                                            dtype=torch.float32)
    return ranks
