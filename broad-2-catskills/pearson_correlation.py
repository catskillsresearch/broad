def pearson_correlation(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute Pearson correlation coefficient between two tensors.
    
    Args:
        x: Input tensor
        y: Input tensor
        eps: Epsilon for numerical stability
    
    Returns:
        Pearson correlation coefficient scalar tensor
    """
    # Flatten tensors to 1D
    x_flat = x.view(-1)
    y_flat = y.view(-1)
    
    # Mean center the data
    x_centered = x_flat - torch.mean(x_flat)
    y_centered = y_flat - torch.mean(y_flat)
    
    # Compute covariance
    covariance = torch.sum(x_centered * y_centered)
    
    # Compute standard deviations with epsilon
    x_std = torch.sqrt(torch.sum(x_centered ** 2) + eps)
    y_std = torch.sqrt(torch.sum(y_centered ** 2) + eps)
    
    # Handle zero-division case
    if x_std < eps or y_std < eps:
        return torch.tensor(0.0, device=x.device)
    
    return covariance / (x_std * y_std)