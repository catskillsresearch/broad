from lightning.pytorch import LightningModule
from torch import nn, optim
import torch

def soft_spearman_proxy(y_hat, y):
    # Standardize predictions and true values along the batch dimension.
    y_hat_std = (y_hat - y_hat.mean(dim=0, keepdim=True)) / (y_hat.std(dim=0, keepdim=True) + 1e-6)
    y_std = (y - y.mean(dim=0, keepdim=True)) / (y.std(dim=0, keepdim=True) + 1e-6)
    # Compute per-feature correlation (approximate differentiable correlation)
    corr_per_feature = torch.sum(y_hat_std * y_std, dim=0) / (y_hat_std.shape[0] - 1)
    # Return the average correlation over features.
    return corr_per_feature.mean()

def soft_spearman_proxy_loss(y_hat, y):
    return -soft_spearman_proxy(y_hat, y)

def average_euclidean_distance(y_hat, y):
    return torch.mean(torch.norm(y_hat - y, p=2, dim=1))

def mean_square_error(y_hat, y):
    return nn.functional.mse_loss(y_hat, y)

class GeneEncoderDecoder(LightningModule):
    def __init__(self, lr=1e-3, loss_function = "mean_square_error"):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*32*3, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256)
        )
        self.decoder = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 460),
            nn.ReLU()  # Ensures non-negative output
        )
        self.lr = lr
        self.set_loss_function(loss_function)
        self.save_hyperparameters()

    def set_loss_function(self, loss_function):
        self.loss_function = loss_function
        self.lossFn = eval(loss_function)

    def loss_fn(self, y_hat, y):
        return self.lossFn(y_hat, y)

    def training_step(self, batch, batch_idx):
        x, y = batch
        z = self.encoder(x)
        y_hat = self.decoder(z)
        loss = self.loss_fn(y_hat, y)
        self.log("train_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        loss = self.loss_fn(y_hat, y)
        # Log the validation loss, aggregated at the end of the epoch
        self.log("val_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        return loss
    
    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.decoder(self.encoder(x)) 
        loss = self.loss_fn(y_hat, y)
        self.log("test_loss", loss, prog_bar=True, on_epoch=True, on_step=False)  # Different metric name for test
        return loss

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)
        