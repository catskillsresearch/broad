import torch

def hard_spearman_validation(y_pred, y_true):
    """
    Calculate Spearman correlation between predictions and ground truth.
    Handles float16 and float32 precision.
    """
    if not y_pred.shape == y_true.shape:
        raise ValueError(f"Shape mismatch: {y_pred.shape} vs {y_true.shape}")
        
    # Get the dtype from the input tensors
    dtype = y_pred.dtype
    device = y_pred.device
    
    batch_size = y_pred.shape[0]
    n_genes = y_pred.shape[1]
    
    # Initialize rank matrices with the same dtype as input
    rank_pred = torch.zeros_like(y_pred)
    rank_true = torch.zeros_like(y_true)
    
    # Create ranks using float tensor instead of long
    ranks = torch.arange(1, n_genes + 1, device=device, dtype=dtype)
    
    for i in range(batch_size):
        # Sort and get indices
        pred_indices = torch.argsort(y_pred[i])
        true_indices = torch.argsort(y_true[i])
        
        # Assign ranks using the float tensor
        rank_pred[i].scatter_(0, pred_indices, ranks)
        rank_true[i].scatter_(0, true_indices, ranks)
    
    # Calculate correlation
    pred_mean = rank_pred.mean(dim=1, keepdim=True)
    true_mean = rank_true.mean(dim=1, keepdim=True)
    
    covariance = ((rank_pred - pred_mean) * (rank_true - true_mean)).sum(dim=1)
    pred_std = torch.sqrt(((rank_pred - pred_mean) ** 2).sum(dim=1))
    true_std = torch.sqrt(((rank_true - true_mean) ** 2).sum(dim=1))
    
    # Handle division by zero
    correlation = covariance / (pred_std * true_std + 1e-8)
    
    # Average over batch
    return correlation.mean()