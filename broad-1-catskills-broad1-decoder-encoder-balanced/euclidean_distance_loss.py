import torch

def euclidean_distance_loss(x, y):
    return torch.sqrt(torch.sum((x - y) ** 2))

# Ensure tensors are on GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.randn(3, 5).to(device)
y = torch.randn(3, 5).to(device)

# Compute loss
loss = euclidean_distance_loss(x, y)
