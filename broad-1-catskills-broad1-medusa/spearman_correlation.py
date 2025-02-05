import torch

import torch
import torch.nn.functional as F
from soft_rank import soft_rank

def spearman_correlation_hard(x, y, eps=1e-6):
    """
    Calculate Spearman correlation between two tensors.
    
    Args:
    x, y: Input tensors of shape (batch_size, vector_length)
    eps: Small epsilon to prevent division by zero
    
    Returns:
    Spearman correlation coefficient
    """
    # Rank the tensors
    x_rank = torch.argsort(torch.argsort(x, dim=1), dim=1).float()
    y_rank = torch.argsort(torch.argsort(y, dim=1), dim=1).float()
    
    # Calculate means
    x_mean = torch.mean(x_rank, dim=1, keepdim=True)
    y_mean = torch.mean(y_rank, dim=1, keepdim=True)
    
    # Calculate covariance
    covariance = torch.sum((x_rank - x_mean) * (y_rank - y_mean), dim=1)
    
    # Calculate standard deviations
    x_std = torch.sqrt(torch.sum((x_rank - x_mean)**2, dim=1) + eps)
    y_std = torch.sqrt(torch.sum((y_rank - y_mean)**2, dim=1) + eps)
    
    # Calculate correlation
    correlation = covariance / (x_std * y_std + eps)
    
    return correlation

def spearman_correlation_soft(x, y, temperature=1.0, eps=1e-6):
    # Soft rank the tensors
    x_rank = soft_rank(x, temperature)
    y_rank = soft_rank(y, temperature)
    
    # Calculate means
    x_mean = torch.mean(x_rank, dim=1, keepdim=True)
    y_mean = torch.mean(y_rank, dim=1, keepdim=True)
    
    # Calculate covariance
    covariance = torch.sum((x_rank - x_mean) * (y_rank - y_mean), dim=1)
    
    # Calculate standard deviations
    x_std = torch.sqrt(torch.sum((x_rank - x_mean)**2, dim=1) + eps)
    y_std = torch.sqrt(torch.sum((y_rank - y_mean)**2, dim=1) + eps)
    
    # Calculate correlation
    correlation = covariance / (x_std * y_std + eps)
    
    return correlation


if __name__=="__main__":
    # Example usage
    batch_size = 32
    vector_length = 460
    torch.manual_seed(42)
    x = torch.randn(batch_size, vector_length, device='cuda')
    y = torch.randn(batch_size, vector_length, device='cuda')
    
    correlation_hard = spearman_correlation_hard(x, y)
    correlation_soft = spearman_correlation_soft(x, y)
    print(correlation_hard.shape)
    print(correlation_hard)
    print(correlation_soft)
    print(correlation_soft-correlation_hard)
