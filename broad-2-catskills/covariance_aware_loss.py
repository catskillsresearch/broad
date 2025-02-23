import torch

def covariance_aware_loss(y_hat, y, gene_covariance):  # Fixed parameter spelling
    assert isinstance(gene_covariance, torch.Tensor), "Expected tensor for covariance matrix"
    residuals = y_hat - y
    quad_form = (residuals.unsqueeze(1) @ gene_covariance @ residuals.unsqueeze(2)).squeeze()
    return torch.mean(quad_form)
