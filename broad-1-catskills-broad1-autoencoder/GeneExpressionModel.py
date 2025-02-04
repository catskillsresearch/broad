import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T

# Data Augmentation
image_augmentations = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomRotation(10),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    T.GaussianBlur(3),
])

def augment_gene_expression(y):
    noise = torch.randn_like(y) * 0.01  # Small noise injection
    return y + noise

# Class-Conditioned Encoder-Decoder Model
class Encoder(nn.Module):
    def __init__(self, latent_dim=1024, num_classes=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(256, latent_dim - num_classes)  # Reserve space for class embedding

    def forward(self, x, class_labels):
        x = self.conv(x).view(x.size(0), -1)
        x = self.fc(x)
        return x

class Decoder(nn.Module):
    def __init__(self, latent_dim=1024, output_dim=460, num_classes=3):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )
    
    def forward(self, x):
        return self.fc(x)

class GeneExpressionModel(nn.Module):
    def __init__(self, latent_dim=1024, output_dim=460, num_classes=3):
        super().__init__()
        self.encoder = Encoder(latent_dim, num_classes)
        self.decoder = Decoder(latent_dim, output_dim, num_classes)
    
    def forward(self, x, class_labels):
        encoded = self.encoder(x, class_labels)
        combined = torch.cat((encoded, class_labels), dim=1)  # Inject class information
        return self.decoder(combined)

# Improved Loss Function
def spearman_loss(pred, target):
    pred_rank = pred.argsort().argsort().float()
    target_rank = target.argsort().argsort().float()
    return -torch.corrcoef(torch.stack([pred_rank, target_rank]))[0, 1]

def custom_loss(pred, target, alpha=0.5):
    spearman = spearman_loss(pred, target)
    mse = F.mse_loss(pred, target)
    return alpha * mse + (1 - alpha) * spearman

if 0:
    # Example Usage
    model = GeneExpressionModel()
    images = torch.randn(16, 3, 32, 32)
    gene_targets = torch.randn(16, 460)
    class_labels = F.one_hot(torch.randint(0, 3, (16,)), num_classes=3).float()
    
    # Forward Pass
    outputs = model(images, class_labels)
    loss = custom_loss(outputs, gene_targets)
    print("Loss:", loss.item())
