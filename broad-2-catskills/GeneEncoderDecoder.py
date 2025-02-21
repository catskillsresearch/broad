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

def average_euclidean_distance(y_hat, y):
    return torch.mean(torch.norm(y_hat - y, p=2, dim=1))

def soft_spearman_proxy_loss(y_hat, y):
    return -soft_spearman_proxy(y_hat, y)

def mean_square_error(y_hat, y):
    return nn.functional.mse_loss(y_hat, y)

def smooth_transition(x, threshold, sharpness=20):  # Reduced from 100
    return 1 / (1 + torch.exp(-sharpness * (x - threshold)))

def mse_to_spearman_loss(y_hat, y, mse_threshold=0.3):  # Increased threshold
    mse = mean_square_error(y_hat, y)
    spearman = soft_spearman_proxy_loss(y_hat, y)
    
    weight = smooth_transition(mse, mse_threshold)
    combined = weight * mse + (1 - weight) * spearman
    
    return combined

class GeneEncoderDecoder(LightningModule):
    def __init__(self, lr=1e-3, loss_function = "mean_square_error"):
        super().__init__()
        # Simplified encoder with strategic dropout
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*32*3, 512),  # Reduced from 1024
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),  # Reduced dropout rate for smaller network
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1)  # Minimal dropout in final layer
        )

        # Simplified decoder with targeted dropout
        self.decoder = nn.Sequential(
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),  # Matched encoder dropout
            nn.Linear(512, 460)  # Direct to output
        )

        self.lr = lr
        self.set_loss_function(loss_function)
        # Initialize containers to store outputs for weighted aggregation
        self._val_step_outputs = []
        self._test_step_outputs = []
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
        batch_size = x.size(0)
        # Save the loss and batch size for later aggregation
        self._val_step_outputs.append({"loss": loss, "batch_size": batch_size})
        # Log the per-batch value if desired
        self.log("val_loss", loss, prog_bar=True, on_epoch=True, on_step=False)

    def on_validation_epoch_end(self):
        total_loss = 0.0
        total_samples = 0
        for out in self._val_step_outputs:
            # Multiply the per-batch average loss by the batch size
            total_loss += out["loss"].item() * out["batch_size"]
            total_samples += out["batch_size"]
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        self.log("avg_val_loss", avg_loss, prog_bar=True)
        # Clear the stored outputs for the next epoch
        self._val_step_outputs.clear()

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        loss = self.loss_fn(y_hat, y)
        batch_size = x.size(0)
        self._test_step_outputs.append({"test_loss": loss, "batch_size": batch_size})
        # For test_step returning a loss is optional here
        return loss

    def on_test_epoch_end(self):
        total_loss = 0.0
        total_samples = 0
        for out in self._test_step_outputs:
            total_loss += out["test_loss"].item() * out["batch_size"]
            total_samples += out["batch_size"]
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        self.log("avg_test_loss", avg_loss, prog_bar=True)
        self._test_step_outputs.clear()
    
    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = {
            "scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, 
                patience=3,
                verbose=True
            ),
            "monitor": "val_loss",
            "interval": "epoch",
            "frequency": 1
        }
        return [optimizer], [scheduler]