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
    
    # Add gene variance filtering HERE
    gene_variance = np.var(genes_matrix, axis=0)
    valid_genes = gene_variance > 1e-4
    genes_matrix = genes_matrix[:, valid_genes]  # Filter low-variance genes
    
    # Rest of original calculation
    centered = genes_matrix - genes_matrix.mean(axis=0)
    genecov = (centered.T @ centered) / (genes_matrix.shape[0] - 1)
    gene_covariance[diagnosis] = torch.from_numpy(genecov).float().to(device)

torch.set_float32_matmul_precision('high')
sweep_config = {
    "method": "grid",
    "metric": {"name": "train_loss", "goal": "minimize"},
    "parameters": {
        "diagnosis": {"values": diagnoses[0:1]},
        "precision": {"value":  "16-mixed"},
        "cudnn_benchmark": {"values": [False]}, # , True]},
        "batch_size": {"values": [32000]}, # , 4000, 8000]},
        "max_epochs": {"value": 100000},
        "lr": {"values": [1e-5]},
        "gradient_clip_val": {"values": [0.5]}, # , 1.0, 2.0]},
        "train_split": {"value": 0.8},
        "val_split": {"value": 0.1},
        "float32_matmul_precision": {"values": ["high"]},
        "regularization_strength": {"values": [ 0.15 ]} 
    }
}

from torch import nn
from covariance_aware_loss import covariance_aware_loss
from mean_square_error import mean_square_error
from differentiable_hard_spearman_validation import differentiable_hard_spearman_validation

class HybridLoss(nn.Module):
    def __init__(self, regularization_strength = 0.1):
        super().__init__()
        self.regularization_strength = regularization_strength
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def forward(self, y_hat, y, gene_covariance):
        if torch.isnan(y_hat).any() or torch.isinf(y_hat).any():
            raise RuntimeError("NaN/Inf in predictions")

        self.cov_loss = covariance_aware_loss(y_hat, y, gene_covariance)
        self.mse = mean_square_error(y_hat, y, gene_covariance)
        self.spearman_loss = -differentiable_hard_spearman_validation(y_hat, y)
                
        return self.cov_loss + self.mse + 10 * self.spearman_loss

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
from mean_square_error import mean_square_error
from torch.optim import AdamW
class GeneEncoderDecoder(LightningModule):
    def __init__(self, lr=1e-3, 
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
        self.lossFn = HybridLoss(regularization_strength = self.regularization_strength)

    def loss_fn(self, y_hat, y):
        return self.lossFn.forward(y_hat, y, self.gene_covariance)
          
    def training_step(self, batch, batch_idx):
        """Perform a single training step."""
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        loss = self.loss_fn(y_hat, y)
        return loss

    # Add to GeneEncoderDecoder class
    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        
        # Gradient preconditioning
        for param in self.parameters():
            if param.grad is not None:
                param.grad = torch.clamp(param.grad, -0.1, 0.1)  # Stabilize noisy gradients
        
        return self.loss_fn(y_hat, y)
    
    def loss_step(self, batch, batch_idx, flavor):
        self.eval()
        with torch.no_grad():
            x, y = batch
            y_hat = self.decoder(self.encoder(x))
            val_loss = self.loss_fn(y_hat, y)            
            hard_spear_corr = -self.lossFn.spearman_loss
            mse = self.lossFn.mse
            cov_loss = self.lossFn.cov_loss
            self.log_dict({
                f"{flavor}_spearman": hard_spear_corr,
                f"{flavor}__mse": mse,
                f"val_loss": val_loss}, prog_bar=True)
            if flavor == 'val':
                self.log_dict({"train_loss": hard_spear_corr}, prog_bar=True)
        self.train()
        return val_loss

    def validation_step(self, batch, batch_idx):
        """Enhanced validation step with correlation tracking"""
        return self.loss_step(batch, batch_idx, 'val')

    def test_step(self, batch, batch_idx):
        """Enhanced test step with proper evaluation mode"""
        return self.loss_step(batch, batch_idx, 'test')

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.lr)
        return optimizer  # Return just the optimizer, no scheduler

from lightning.pytorch.callbacks import Callback
import wandb, os, glob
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

            # Check for an existing checkpoint in the directory for this run.
            ckpt_pattern = f"checkpoints/genes_{run.config.diagnosis}*/best-*.ckpt"
            ckpt_files = glob.glob(ckpt_pattern)
            ckpt_path = max(ckpt_files, key=os.path.getctime) if ckpt_files else None
            if ckpt_path:
                print(f"Resuming training from checkpoint: {ckpt_path}")
            else:
                print("HAHAHA")

            pltrainer = Trainer(
                precision=run.config.precision,
                gradient_clip_val=run.config.gradient_clip_val,
                gradient_clip_algorithm="value",
                max_epochs=run.config.max_epochs,
                logger=WandbLogger(),
                enable_progress_bar=True,
                log_every_n_steps=1,
                callbacks=[
                    early_stop_callback, 
                    checkpoint_callback,         
                    LearningRateMonitor(logging_interval='step')
                ]
            )

            pltrainer.fit(model, datamodule=dm, ckpt_path=ckpt_path)
            pltrainer.test(model, datamodule=dm, ckpt_path=ckpt_path)

    return trainer

if __name__=="__main__":
    trainer = bind_trainer(diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance)
    sweep_id = wandb.sweep(sweep_config, project="gene-encoder-decoder")
    wandb.agent(sweep_id, trainer)
wandb.finish()