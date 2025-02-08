import torch
import torch.nn.functional as F
from soft_rank import soft_rank

def soft_spearman_validation(y_pred, y_true, regularization_strength=0.45):
    """
    Differentiable approximation of Spearman's rank correlation for a batch.

    Args:
        y_pred: Predicted tensor of shape (batch_size, num_features)
        y_true: Ground truth tensor of shape (batch_size, num_features)
        regularization_strength: Controls softness of ranking (higher is more relaxed)

    Returns:
        A scalar representing the batchwise Spearman correlation.
    """
    ranks_pred = soft_rank(y_pred, regularization_strength)
    ranks_true = soft_rank(y_true, regularization_strength)
    
    # Compute mean and standard deviation for ranks (per-sample)
    mean_pred = ranks_pred.mean(dim=1, keepdim=True)
    mean_true = ranks_true.mean(dim=1, keepdim=True)
    std_pred = ranks_pred.std(dim=1, unbiased=False, keepdim=True)
    std_true = ranks_true.std(dim=1, unbiased=False, keepdim=True)
    
    # Compute covariance and Spearman correlation per sample
    cov = ((ranks_pred - mean_pred) * (ranks_true - mean_true)).mean(dim=1)
    spearman_per_sample = cov / (std_pred.squeeze() * std_true.squeeze() + 1e-6)
    
    # Average across the batch to match `hard_spearman_validation` aggregation
    return spearman_per_sample.mean()

if __name__=="__main__":
    from hard_spearman_validation import hard_spearman_validation
    import numpy as np
    
    def generate_tensors_with_spearman_around_0_5():
        # Generate a base tensor
        base_tensor = torch.randn(2700, 460)
        
        # Create a noisy version with some correlation
        noisy_tensor = base_tensor + torch.randn(2700, 460) * 1.5  # Increase noise to reduce correlation
        
        # Introduce some randomness to further reduce correlation
        noisy_tensor = noisy_tensor + torch.randn(2700, 460) * 0.5
        
        return base_tensor, noisy_tensor
    
    # Generate tensors
    y_pred, y_true = generate_tensors_with_spearman_around_0_5()
    
    # Compute soft Spearman validation
    for strength in np.arange(0.1,1.1,0.1):
        hard_spearman = hard_spearman_validation(y_pred, y_true)
        soft_spearman = soft_spearman_validation(y_pred, y_true, regularization_strength=strength)
        print(f'strength {strength:0.3f} hard {hard_spearman} soft {soft_spearman}')


