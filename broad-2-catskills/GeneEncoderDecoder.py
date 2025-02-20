from lightning.pytorch import LightningModule
from torch import nn, optim

class GeneEncoderDecoder(LightningModule):
    def __init__(self, lr=1e-3):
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
        self.save_hyperparameters()

    def loss_fn(self, y_hat, y):
        return nn.functional.mse_loss(y_hat, y)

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
        