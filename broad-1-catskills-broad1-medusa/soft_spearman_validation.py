import torch
import torch.nn.functional as F
from soft_rank import soft_rank

def soft_spearman_validation(y_pred, y_true, regularization_strength=1.0):
    """
    Differentiable approximation of Spearman's rank correlation for a batch.

    Args:
        y_pred: Predicted tensor of shape (batch_size, num_features)
        y_true: Ground truth tensor of shape (batch_size, num_features)
        regularization_strength: Controls softness of ranking (higher is more relaxed)

    Returns:
        A scalar representing the batchwise Spearman correlation.
    """
    # Compute soft ranks for predictions and ground truth
    ranks_pred = torch.stack([soft_rank(row, regularization_strength) for row in y_pred])
    ranks_true = torch.stack([soft_rank(row, regularization_strength) for row in y_true])

    # Compute mean and standard deviation for ranks
    mean_pred, mean_true = ranks_pred.mean(dim=1, keepdim=True), ranks_true.mean(dim=1, keepdim=True)
    std_pred, std_true = ranks_pred.std(dim=1, unbiased=False, keepdim=True), ranks_true.std(dim=1, unbiased=False, keepdim=True)

    # Compute Spearman correlation for each sample in the batch
    cov = ((ranks_pred - mean_pred) * (ranks_true - mean_true)).mean(dim=1)
    spearman_corr = cov / (std_pred * std_true + 1e-6)

    # Average Spearman correlation across the batch
    return spearman_corr.mean()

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


