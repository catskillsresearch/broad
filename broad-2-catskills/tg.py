import torch, wandb, os
import lightning.pytorch as pl
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf
from set_random_seeds import set_random_seeds
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from read_assets_from_h5 import read_assets_from_h5
from load_adata import load_adata
import numpy as np
from relabel import relabel

# Load configuration and data
config = OmegaConf.load('resources/config.yaml')
diagnoses = ['UC_I', 'UC_NI', 'DC']

assets, _ = read_assets_from_h5(config.all_h5_balanced_train_fn)
X_train = assets['img']
y_train = load_adata(config.all_h5ad_balanced_train_fn, normalize=config.normalize).values
labels = assets['barcode'][:, 0]
labels = np.vectorize(lambda x: x.decode('utf-8').split('_x')[0])(labels)
labels = np.vectorize(relabel)(labels)
diagnosis_mask = {label: labels == label for label in diagnoses}

# Input validation
assert not np.isnan(X_train).any(), "NaN values found in training images"
assert not np.isinf(y_train).any(), "Inf values found in training labels"

X_train_diagnosis = {diagnosis: X_train[mask] for diagnosis, mask in diagnosis_mask.items()}
y_train_diagnosis = {diagnosis: y_train[mask] for diagnosis, mask in diagnosis_mask.items()}

gene_covariance = {}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for diagnosis, mask in diagnosis_mask.items():
    genes_matrix = y_train[mask]
    centered = genes_matrix - genes_matrix.mean(axis=0)
    genecov = (centered.T @ centered) / (genes_matrix.shape[0] - 1)
    gene_covariance[diagnosis] = torch.from_numpy(genecov).float().to(device)

sweep_config = {
    "method": "grid",
    "metric": {"name": "train_loss", "goal": "minimize"},
    "parameters": {
        "diagnosis": {"values": diagnoses[0:1]},
        "precision": {"values": ["16-mixed"]},
        "cudnn_benchmark": {"values": [False]},
        "loss_function": {"values": [
            "hybrid_loss"  # New loss function option
        ]},
        "batch_size": {"value": 36000},
        "max_epochs": {"value": 1000},
        "lr": {"values": [1e-4]},
        "float32_matmul_precision": {"value": "high"},
    }
}

class ActualDataModule(pl.LightningDataModule):
    def __init__(self, images, genes, batch_size=512):
        super().__init__()
        self.batch_size = batch_size
        self.images = torch.from_numpy(images).float()
        self.genes = torch.from_numpy(genes).float()
        self.setup()

    def setup(self, stage=None):
        full_dataset = TensorDataset(self.images, self.genes)
        train_size = int(0.80 * len(self.images))
        val_size = int(0.15 * len(self.images))
        test_size = len(self.images) - train_size - val_size
        self.train_ds, self.val_ds, self.test_ds = random_split(
            full_dataset, [train_size, val_size, test_size]
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            num_workers=4
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size,
            num_workers=4
        )


def average_euclidean_distance(y_hat, y, gene_covariance):
    return torch.mean(torch.norm(y_hat - y, p=2, dim=1))

def soft_spearman_proxy_loss(y_hat, y, gene_covariance):
    return -soft_spearman_proxy(y_hat, y)

def mean_square_error(y_hat, y, gene_covariance):
    return nn.functional.mse_loss(y_hat, y)

def smooth_transition(x, threshold, sharpness=20):
    return 1 / (1 + torch.exp(-sharpness * (x - threshold)))

def mse_to_spearman_loss(y_hat, y, gene_covariance, mse_threshold=0.3):
    mse = mean_square_error(y_hat, y)
    spearman = soft_spearman_proxy_loss(y_hat, y, gene_covariance)
    weight = smooth_transition(mse, mse_threshold)
    return weight * mse + (1 - weight) * spearman

def soft_spearman_proxy(y_hat, y):
    y_hat_std = (y_hat - y_hat.mean(dim=0, keepdim=True)) / (y_hat.std(dim=0, keepdim=True) + 1e-6)
    y_std = (y - y.mean(dim=0, keepdim=True)) / (y.std(dim=0, keepdim=True) + 1e-6)
    corr_per_feature = torch.sum(y_hat_std * y_std, dim=0) / (y_hat_std.shape[0] - 1)
    return corr_per_feature.mean()

def covariance_aware_loss(y_hat, y, gene_covariance):
    residuals = y_hat - y  # (batch_size, 460)
    quad_form = torch.einsum('bi,ij,bj->b', residuals, gene_covariance, residuals)
    return torch.mean(quad_form)

class HybridLoss(nn.Module):
    def __init__(self, transition_epochs=100):
        super().__init__()
        self.register_buffer('transition_epochs', torch.tensor(transition_epochs, dtype=torch.int64))
        self.register_buffer('cov_ema', torch.tensor(0.0))  # Tensor buffer
        self.alpha = 0.95
        self.register_buffer('current_epoch', torch.tensor(0, dtype=torch.int64))

    def forward(self, y_hat, y, gene_covariance):
        cov_loss = covariance_aware_loss(y_hat, y, gene_covariance)
        spear_loss = -soft_spearman_proxy(y_hat, y)
        
        # Update EMA with tensor operations
        self.cov_ema.data = self.alpha * self.cov_ema + (1 - self.alpha) * cov_loss.detach()
        
        if self.current_epoch < self.transition_epochs:
            phase_progress = self.current_epoch.float() / self.transition_epochs.float()
            cov_weight = 1 - phase_progress
        else:
            # Maintain tensor operations for entire calculation
            rel_change = (cov_loss.detach() - self.cov_ema).abs() / (self.cov_ema + 1e-8)
            cov_weight = torch.sigmoid(
                10 * (rel_change - torch.tensor(0.05, device=rel_change.device))
            )
        
        # Normalization with tensor-safe operations
        cov_scale = 1 / (self.cov_ema + 1e-8)
        spear_scale = 1 / (spear_loss.detach().abs() + 1e-8)
        
        return cov_weight * cov_loss * cov_scale + (1 - cov_weight) * spear_loss * spear_scale

class GeneEncoderDecoder(LightningModule):
    def __init__(self, lr=1e-3, loss_function="mean_square_error", 
                 gene_covariance=None):
        super().__init__()
        
        # Encoder with increased capacity (1024 hidden units)
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*32*3, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # Decoder with increased capacity (1024 hidden units)
        self.decoder = nn.Sequential(
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 460)
        )

        self.lr = lr
        self.gene_covariance = gene_covariance
       
        # Set the loss function dynamically
        self.set_loss_function(loss_function)

    def set_loss_function(self, loss_function):
        """Set the loss function dynamically based on the configuration."""
        self.loss_function = loss_function
        if loss_function == "hybrid_loss":
            self.lossFn = HybridLoss(transition_epochs=100)  # Longer transition period
        else:
            self.lossFn = eval(loss_function)

    def loss_fn(self, y_hat, y):
        """Compute the loss using the selected loss function."""
        if isinstance(self.lossFn, HybridLoss):
            return self.lossFn(y_hat, y, self.gene_covariance)
        return self.lossFn(y_hat, y, self.gene_covariance)

    def on_train_epoch_start(self):
        """Update the current epoch for the HybridLoss."""
        if isinstance(self.lossFn, HybridLoss):
            # Convert to tensor and match device
            self.lossFn.current_epoch = torch.tensor(
                self.current_epoch,
                dtype=torch.int64,
                device=self.lossFn.current_epoch.device
            )

    def training_step(self, batch, batch_idx):
        """Perform a single training step."""
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        loss = self.loss_fn(y_hat, y)
        self.log("train_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        return loss

    def validation_step(self, batch, batch_idx):
        """Enhanced validation step with correlation tracking"""
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        val_loss = self.loss_fn(y_hat, y)
        spear_corr = soft_spearman_proxy(y_hat, y)
        
        self.log_dict({
            "val_loss": val_loss,
            "val_spearman": spear_corr
        }, prog_bar=True)
        return val_loss
        
    def test_step(self, batch, batch_idx):
        """Enhanced test step with proper evaluation mode"""
        self.eval()
        with torch.no_grad():
            x, y = batch
            y_hat = self.decoder(self.encoder(x))
            test_loss = self.loss_fn(y_hat, y)
            
            # Calculate correlation metrics for analysis
            spear_corr = soft_spearman_proxy(y_hat, y)
            self.log_dict({
                "test_loss": test_loss,
                "test_spearman": spear_corr
            }, prog_bar=True)
            
        return test_loss

    def configure_optimizers(self):
        """Define optimizer and learning rate scheduler."""
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        
        # Optional: Add a learning rate scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"}}

class ResetEarlyStopping(EarlyStopping):
    def __init__(self, *args, **kwargs):
        # Remove hardcoded monitor and set default parameters
        kwargs.setdefault("monitor", "val_test_discrepancy")
        kwargs.setdefault("patience", 15)
        kwargs.setdefault("min_delta", 0.005)
        kwargs.setdefault("mode", "min")
        kwargs.setdefault("verbose", True)
        
        super().__init__(*args, **kwargs)

    def on_validation_end(self, trainer, pl_module):
        """Track discrepancy between validation and test metrics"""
        val_loss = trainer.callback_metrics.get("val_loss")
        test_loss = trainer.callback_metrics.get("test_loss")
        
        if val_loss is not None and test_loss is not None:
            discrepancy = torch.abs(val_loss - test_loss)
            pl_module.log("val_test_discrepancy", discrepancy)
            
            current_score = discrepancy.item()
            if self.current_score - self.best_score > self.min_delta:
                self.wait_count = 0
            else:
                self.wait_count += 1

            if self.wait_count >= self.patience:
                self.stopped_epoch = trainer.current_epoch
                trainer.should_stop = True

def bind_trainer(diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance):
    """Bind the trainer to specific diagnosis and data."""
    def trainer():
        with wandb.init() as run:
            set_random_seeds()
            torch.backends.cudnn.benchmark = run.config.cudnn_benchmark
            torch.set_float32_matmul_precision(run.config.float32_matmul_precision)
            
            dgn = run.config.diagnosis
            mask = diagnosis_mask[dgn]
            images, genes, genecov = X_train_diagnosis[dgn], y_train_diagnosis[dgn], gene_covariance[dgn]
            
            run.name = f"genes_{run.config.diagnosis}_{run.config.loss_function}_{run.config.lr}"

            dm = ActualDataModule(images, genes, batch_size=run.config.batch_size)
            dm.prepare_data()

            model = GeneEncoderDecoder(
                lr=run.config.lr,
                gene_covariance=genecov,
                loss_function=run.config.loss_function
            )

            checkpoint_callback = ModelCheckpoint(
                monitor="val_loss",
                mode="min",
                save_top_k=1,
                dirpath=f"checkpoints/{run.name}/",
                filename="best-{epoch:02d}-{val_loss:.2f}",
                auto_insert_metric_name=False
            )

            early_stop_callback = ResetEarlyStopping(
                monitor="val_loss",
                patience=10,
                min_delta=0.001,
                mode="min",
                verbose=True
            )

            pltrainer = Trainer(
                precision=run.config.precision,
                max_epochs=run.config.max_epochs,
                logger=WandbLogger(),
                enable_progress_bar=True,
                gradient_clip_val=0.5,
                log_every_n_steps=1,
                callbacks=[early_stop_callback, checkpoint_callback],
                accumulate_grad_batches=4  # Gradient accumulation for stability
            )

            pltrainer.fit(model, datamodule=dm)
            pltrainer.test(model, datamodule=dm)

    return trainer

trainer = bind_trainer(diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance)
sweep_id = wandb.sweep(sweep_config, project="gene-encoder-decoder")
wandb.agent(sweep_id, trainer)
wandb.finish()