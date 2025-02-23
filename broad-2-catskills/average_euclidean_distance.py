import torch

def average_euclidean_distance(y_hat, y, gene_covariance):
    return torch.mean(torch.norm(y_hat - y, p=2, dim=1))
