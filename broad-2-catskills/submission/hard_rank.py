import torch

def hard_rank(y_pred):
    """
    Calculate Spearman rank.
    Handles float16 and float32 precision.
    """
        
    # Get the dtype from the input tensors
    dtype = y_pred.dtype
    device = y_pred.device
    batch_size = y_pred.shape[0]
    n_genes = y_pred.shape[1]
    # Initialize rank matrices with the same dtype as input
    rank_pred = torch.zeros_like(y_pred)
    # Create ranks using float tensor instead of long
    ranks = torch.arange(1, n_genes + 1, device=device, dtype=dtype)
    for i in range(batch_size):
        # Sort and get indices
        pred_indices = torch.argsort(y_pred[i])
        rank_pred[i].scatter_(0, pred_indices, ranks)
    return rank_pred    