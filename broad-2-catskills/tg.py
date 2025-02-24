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
        "batch_size": {"values": [4000]}, # , 4000, 8000]},
        "max_epochs": {"value": 1000},
        "lr": {"values": [5e-5]}, # , 1e-5, 5e-6]},
        "gradient_clip_val": {"values": [0.5]}, # , 1.0, 2.0]},
        "transition_epochs": {"values": [5]}, # , 10]},
        "train_split": {"value": 0.8},
        "val_split": {"value": 0.1},
        "float32_matmul_precision": {"values": ["medium"]},
        "regularization_strength": {"values": [ 0.15 ]} # , 0.2, 0.25, 0.3, 0.35]} # 0.02, 0.05, 0.1, 
    }
}

from torch import nn
from covariance_aware_loss import covariance_aware_loss
from mean_square_error import mean_square_error
from soft_spearman_validation_loss import soft_spearman_validation_loss

class HybridLoss(nn.Module):
    def __init__(self, regularization_strength=0.1, mse_weight=0.3, cov_weight=0.3):
        super().__init__()
        self.reg_strength = regularization_strength
        self.mse_weight = mse_weight
        self.cov_weight = cov_weight
        self.spearman_weight = 1 - (mse_weight + cov_weight)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def forward(self, y_hat, y, gene_covariance):
        # Base losses
        cov_loss = covariance_aware_loss(y_hat, y, gene_covariance)
        mse_loss = mean_square_error(y_hat, y, gene_covariance)
        
        # Improved spearman with gradient stabilization
        spearman_loss = soft_spearman_validation_loss(
            y_hat, 
            y,
            self.reg_strength
        )
        
        # Adaptive weighting
        total_loss = (
            self.cov_weight * cov_loss +
            self.mse_weight * mse_loss +
            self.spearman_weight * spearman_loss
        )
        
        return total_loss


class ResidualBlock(nn.Module):
    def __init__(self, in_features, dropout=0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(in_features, 2048),
            nn.BatchNorm1d(2048),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        self.shortcut = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.BatchNorm1d(1024)
        ) if in_features != 1024 else nn.Identity()

    def forward(self, x):
        return self.shortcut(x) + self.block(x)


from lightning.pytorch import LightningModule
from soft_spearman_validation import soft_spearman_validation
from hard_spearman_validation import hard_spearman_validation
from mean_square_error import mean_square_error
from torch.optim import AdamW
import torch.nn.functional as F
class GeneEncoderDecoder(LightningModule):
    def __init__(self, lr=5e-5, gene_covariance=None, regularization_strength=0.15):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Flatten(),
            ResidualBlock(32*32*3),
            ResidualBlock(1024),
            nn.Linear(1024, 768),
            nn.BatchNorm1d(768),
            nn.SiLU()
        )
        
        self.decoder = nn.Sequential(
            ResidualBlock(768),
            nn.Linear(1024, 460),
            nn.Softplus()
        )
        
        self.lr = lr
        self.gene_covariance = gene_covariance
        self.regularization_strength = regularization_strength
        self.loss_fn = HybridLoss(
            regularization_strength=regularization_strength,
            mse_weight=0.3,
            cov_weight=0.3
        )
        
    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "frequency": 100
            }
        }
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        loss = self.loss_fn(y_hat, y, self.gene_covariance)
        # self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        y_hat = y_hat.to(dtype=y.dtype)
        
        # Calculate metrics
        val_loss = self.loss_fn(y_hat, y, self.gene_covariance)
        soft_spear = soft_spearman_validation(y_hat, y, self.regularization_strength)
        hard_spear = hard_spearman_validation(y_hat, y)
        mse = F.mse_loss(y_hat, y)
        
        # Log metrics with alignment constraints
        self.log_dict({
            "val_loss": val_loss,
            "val_soft_spearman": soft_spear,
            "val_hard_spearman": hard_spear,
            "val_mse": mse,
            "train_loss": hard_spear
        }, prog_bar=True),
        
        # Add penalty for spearman divergence
        if (soft_spear - hard_spear).abs() > 0.15:
            return val_loss + 0.1 * (soft_spear - hard_spear).abs()
        return val_loss
        
    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        y_hat = y_hat.to(dtype=y.dtype)
        # Calculate metrics
        test_loss = self.loss_fn(y_hat, y, self.gene_covariance)
        soft_spear = soft_spearman_validation(y_hat, y, self.regularization_strength)
        hard_spear = hard_spearman_validation(y_hat, y)
        mse = F.mse_loss(y_hat, y)
        
        # Log metrics with alignment constraints
        self.log_dict({
            "test_loss": test_loss,
            "test_soft_spearman": soft_spear,
            "test_hard_spearman": hard_spear,
            "test_mse": mse
        }, prog_bar=True)
        
        # Add penalty for spearman divergence
        if (soft_spear - hard_spear).abs() > 0.15:
            return test_loss + 0.1 * (soft_spear - hard_spear).abs()
        return test_loss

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
            
            run.name = f"genes_{run.config.diagnosis}_lr_{run.config.lr}"

            dm = ActualDataModule(images, genes, batch_size=run.config.batch_size, train_split = run.config.train_split, val_split = run.config.val_split)
            dm.prepare_data()

            model = GeneEncoderDecoder(
                lr=run.config.lr,
                gene_covariance=genecov,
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