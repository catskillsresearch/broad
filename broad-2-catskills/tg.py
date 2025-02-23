# Load configuration and data
from omegaconf import OmegaConf
config = OmegaConf.load('resources/config.yaml')
diagnoses = ['UC_I', 'UC_NI', 'DC']

from read_assets_from_h5 import read_assets_from_h5
assets, _ = read_assets_from_h5(config.all_h5_balanced_train_fn)
X_train = assets['img']

from load_adata import load_adata
y_train = load_adata(config.all_h5ad_balanced_train_fn, normalize=config.normalize).values
labels = assets['barcode'][:, 0]

import numpy as np
labels = np.vectorize(lambda x: x.decode('utf-8').split('_x')[0])(labels)

from relabel import relabel
labels = np.vectorize(relabel)(labels)
diagnosis_mask = {label: labels == label for label in diagnoses}

# Input validation
assert not np.isnan(X_train).any(), "NaN values found in training images"
assert not np.isinf(y_train).any(), "Inf values found in training labels"

X_train_diagnosis = {diagnosis: X_train[mask] for diagnosis, mask in diagnosis_mask.items()}
y_train_diagnosis = {diagnosis: y_train[mask] for diagnosis, mask in diagnosis_mask.items()}

import torch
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
        "precision": {"values": ["16-mixed"]}, # "32-true", 
        "cudnn_benchmark": {"values": [False]}, # , True]},
        "loss_function": {"values": ["hybrid_loss"]},  # "mse_to_spearman_loss",
        "batch_size": {"values": [2000]}, # , 4000, 8000]},
        "max_epochs": {"value": 1000},
        "lr": {"values": [5e-5]}, # , 1e-5, 5e-6]},
        "gradient_clip_val": {"values": [0.5]}, # , 1.0, 2.0]},
        "transition_epochs": {"values": [5]}, # , 10]},
        "train_split": {"value": 0.8},
        "val_split": {"value": 0.1},
        "float32_matmul_precision": {"values": ["medium", "high"]},
        "regularization_strength": {"values": [ 0.15 ]} # , 0.2, 0.25, 0.3, 0.35]} # 0.02, 0.05, 0.1, 
    }
}



from torch import nn
from covariance_aware_loss import covariance_aware_loss
from mse_to_spearman_loss import mse_to_spearman_loss

class HybridLoss(nn.Module):
    def __init__(self, transition_epochs=20, regularization_strength = 0.1):
        super().__init__()
        self.alpha = 0.99
        self.transition_epochs = transition_epochs  # Now stored as regular Python int
        self.regularization_strength = regularization_strength
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Only register necessary buffers
        self.register_buffer('cov_ema', torch.tensor(0.0, device=self.device))
        
        # Removed current_epoch buffer - will be set via Lightning
        self.current_epoch = 0  # Tracked as Python integer

    def forward(self, y_hat, y, gene_covariance):
        if torch.isnan(y_hat).any() or torch.isinf(y_hat).any():
            raise RuntimeError("NaN/Inf in predictions")

        cov_loss = covariance_aware_loss(y_hat, y, gene_covariance)
        spear_loss = mse_to_spearman_loss(y_hat, y, gene_covariance, 0.15, self.regularization_strength)
        
        # Numerical stability enhancements
        spear_loss = torch.clamp(spear_loss, min=1e-4, max=1.999)
        cov_loss = cov_loss + 1e-4  # Prevent zero-division

        # EMA update with gradient detachment
        self.cov_ema.data = self.alpha * self.cov_ema + (1 - self.alpha) * cov_loss.detach()

        # Phase determination using plain integers
        if self.current_epoch < self.transition_epochs:
            phase_progress = self.current_epoch / self.transition_epochs  # Python float division
            cov_weight = 1 - phase_progress
        else:
            # Maintain tensor ops for GPU acceleration
            rel_change = (cov_loss.detach() - self.cov_ema).abs() / (self.cov_ema + 1e-8)
            cov_weight = torch.sigmoid(
                10 * (rel_change - 0.05)  # 0.05 as float instead of tensor
            )

        # Scaling factors with stability
        cov_scale = 1 / (self.cov_ema.clamp_min(1e-4) + 1e-8)
        spear_scale = 1 / (spear_loss.detach().abs().clamp_min(1e-4) + 1e-8)
                
        return cov_weight * cov_loss * cov_scale + (1 - cov_weight) * spear_loss * spear_scale

class ResidualBlock(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        self.shortcut = nn.Linear(in_features, 1024) if in_features != 1024 else nn.Identity()
    
    def forward(self, x):
        return self.shortcut(x) + self.block(x)

from lightning.pytorch import LightningModule
from soft_spearman_validation import soft_spearman_validation
from hard_spearman_validation import hard_spearman_validation
from mean_square_error import mean_square_error
from torch.optim import AdamW
class GeneEncoderDecoder(LightningModule):
    def __init__(self, lr=1e-3, 
                 loss_function="mean_square_error", 
                 gene_covariance=None, 
                 regularization_strength = 0.1):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Flatten(),
            ResidualBlock(32*32*3),  # Now handles 3072 → 1024 properly
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        self.decoder = nn.Sequential(
            ResidualBlock(512),       # 512 → 1024
            nn.Linear(1024, 460)
        )
        self.lr = lr
        self.gene_covariance = gene_covariance
        self.regularization_strength = regularization_strength

        # Set the loss function dynamically
        self.set_loss_function(loss_function)

    def set_loss_function(self, loss_function):
        """Set the loss function dynamically based on the configuration."""
        self.loss_function = loss_function
        if loss_function == "hybrid_loss":
            self.lossFn = HybridLoss(transition_epochs=10, 
                                     regularization_strength = self.regularization_strength)
        else:
            self.lossFn = eval(loss_function)

    def loss_fn(self, y_hat, y):
        """Compute the loss using the selected loss function."""
        if isinstance(self.lossFn, HybridLoss):
            return self.lossFn.forward(y_hat, y, self.gene_covariance)
        return self.lossFn(y_hat, y, self.gene_covariance)

    def on_train_epoch_start(self):
        """Update the current epoch for the HybridLoss."""
        if isinstance(self.lossFn, HybridLoss):
            self.lossFn.current_epoch = self.current_epoch
            
    def training_step(self, batch, batch_idx):
        """Perform a single training step."""
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        loss = self.loss_fn(y_hat, y)
        # self.log("train_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        return loss

    def validation_step(self, batch, batch_idx):
        """Enhanced validation step with correlation tracking"""
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        val_loss = self.loss_fn(y_hat, y)
        ###problemo 
        spear_corr = soft_spearman_validation(y_hat, y, regularization_strength = self.regularization_strength)
        spearman = hard_spearman_validation(y_hat, y)
        mse = mean_square_error(y_hat, y, self.gene_covariance)
        self.log_dict({
            "val_soft_spearman": spear_corr,
            "train_loss": spearman,
            "val_loss": -spearman,
            "val_mse": mse}, prog_bar=True)

        return val_loss
        
    def test_step(self, batch, batch_idx):
        """Enhanced test step with proper evaluation mode"""
        self.eval()
        with torch.no_grad():
            x, y = batch
            y_hat = self.decoder(self.encoder(x))
            test_loss = self.loss_fn(y_hat, y)
            
            # Calculate correlation metrics for analysis
            spear_corr = soft_spearman_validation(y_hat, y, regularization_strength = self.regularization_strength)
            spearman = hard_spearman_validation(y_hat, y)
            self.log_dict({
                "test_loss": test_loss,
                "test_soft_spearman": spear_corr,
                "test_hard_spearman": spearman,
            }, prog_bar=True)
            
        return test_loss

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.lr)
        return optimizer  # Return just the optimizer, no scheduler

from lightning.pytorch.callbacks import Callback
class GradientNoiseCallback(Callback):
    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        for param in pl_module.parameters():
            if param.grad is not None:
                noise = torch.randn_like(param.grad) * 0.01 * (1 - trainer.current_epoch/100)
                param.grad += noise

import wandb
from set_random_seeds import set_random_seeds
from ActualDataModule import ActualDataModule
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from ResetEarlyStopping import ResetEarlyStopping
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import WandbLogger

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
            
            run.name = f"genes_{run.config.diagnosis}_loss_{run.config.loss_function}_lr_{run.config.lr}"

            dm = ActualDataModule(images, genes, batch_size=run.config.batch_size, train_split = run.config.train_split, val_split = run.config.val_split)
            dm.prepare_data()

            model = GeneEncoderDecoder(
                lr=run.config.lr,
                gene_covariance=genecov,
                loss_function=run.config.loss_function,
                regularization_strength = run.config.regularization_strength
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
                gradient_clip_val=0.5,
                gradient_clip_algorithm="value",
                max_epochs=run.config.max_epochs,
                logger=WandbLogger(),
                enable_progress_bar=True,
                log_every_n_steps=1,
                callbacks=[
                    early_stop_callback, 
                    checkpoint_callback,         
                    GradientNoiseCallback(),
                    LearningRateMonitor(logging_interval='step')
                ]
            )

            pltrainer.fit(model, datamodule=dm)
            pltrainer.test(model, datamodule=dm)

    return trainer

trainer = bind_trainer(diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance)
sweep_id = wandb.sweep(sweep_config, project="gene-encoder-decoder")
wandb.agent(sweep_id, trainer)
wandb.finish()