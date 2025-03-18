# Enhanced Gene Expression Prediction Pipeline with Biological Validation
# Version 2.1 (2025-03-01) - Incorporates [3][5][6][8][10] research insights

# Configuration and Data Loading --------------------------------------------------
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

# Enhanced Input Validation with Biological Checks ---------------------------------
assert not np.isnan(X_train).any(), "NaN values found in training images"
assert not np.isinf(y_train).any(), "Inf values found in training labels"
assert y_train.shape[1] == 460, "Gene count mismatch with biological expectations"

X_train_diagnosis = {diagnosis: X_train[mask] for diagnosis, mask in diagnosis_mask.items()}
y_train_diagnosis = {diagnosis: y_train[mask] for diagnosis, mask in diagnosis_mask.items()}

# Biologically-Informed Covariance Calculation -------------------------------------
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

gene_covariance = {}
for diagnosis, mask in diagnosis_mask.items():
    genes_matrix = y_train[mask]
    
    # Calculate gene variances and create boolean mask
    gene_variance = np.var(genes_matrix, axis=0)
    valid_genes_mask = gene_variance > 1e-4
    genes_matrix = genes_matrix[:, valid_genes_mask]
    
    # Calculate covariance matrix
    centered = genes_matrix - genes_matrix.mean(axis=0)
    genecov = (centered.T @ centered) / (genes_matrix.shape[0] - 1)
    
    # Add regularization and store
    genecov += 1e-4 * np.eye(genecov.shape[0])  # Numerical stability
    
    gene_covariance[diagnosis] = {
        'cov': torch.from_numpy(genecov).float().to(device),
        'valid_genes': torch.tensor(valid_genes_mask, dtype=torch.bool).to(device),
        'variances': torch.from_numpy(gene_variance[valid_genes_mask]).float().to(device)
    }

torch.set_float32_matmul_precision('high')

# Enhanced Training Configuration --------------------------------------------------
sweep_config = {
    "method": "grid",
    "metric": {"name": "val_spearman", "goal": "maximize"},
    "parameters": {
        "diagnosis": {"values": diagnoses[0:1]},
        "precision": {"value": "16-mixed"},
        "cudnn_benchmark": {"values": [True]},
        "batch_size": {"values": [16000]},
        "max_epochs": {"value": 100000},
        "lr": {"values": [3e-5]},
        "gradient_clip_val": {"values": [0.2]},
        "train_split": {"value": 0.8},
        "val_split": {"value": 0.1},
        "float32_matmul_precision": {"values": ["high"]},
        "regularization_strength": {"values": [0.25]},
        "spearman_weight": {"values": [1000]}
    }
}

# Enhanced Model Architecture ------------------------------------------------------
from torch import nn
import torch.nn.utils.spectral_norm as spectral_norm
from covariance_aware_loss import covariance_aware_loss
from mean_square_error import mean_square_error
from differentiable_hard_spearman_validation import differentiable_hard_spearman_validation

class HybridLoss(nn.Module):
    def __init__(self, gene_covariance, regularization_strength=0.1, spearman_weight=1000):
        super().__init__()
        # Biological constraints initialization
        self.regularization_strength = regularization_strength
        self.base_spearman_weight = spearman_weight
        self.mse_weight = 50.0  # Enhanced from original 10.0
        self.var_weight = 5.0    # New variance matching term
        self.current_epoch = 0
        # Biological reference data storage
        self.register_buffer('valid_genes_mask', 
                           torch.tensor(gene_covariance['valid_genes'], dtype=torch.bool))
        self.register_buffer('reference_variances',
                           torch.var(torch.tensor(gene_covariance['cov']), dim=0))
        self.cov_loss  = self.raw_mse = self.spearman_loss = self.bio_regularization = 0
        self.mse_criterion = nn.MSELoss()  # Instantiate MSE loss once
        
    def forward(self, y_hat, y, gene_covariance):
        # Gradient stabilization and NaN handling
        if torch.isnan(y_hat).any() or torch.isinf(y_hat).any():
            return torch.tensor(0.0, requires_grad=True).to(y_hat.device)
        
        # Core biological metrics calculation
        self.cov_loss = covariance_aware_loss(y_hat, y, gene_covariance['cov'])
        self.spearman_loss = -differentiable_hard_spearman_validation(y_hat, y)
        
        # Normalized MSE with biological variance scaling
        scaled_diff = (y_hat[:, self.valid_genes_mask] - y[:, self.valid_genes_mask]) / torch.sqrt(self.reference_variances + 1e-6)
        self.raw_mse = self.mse_criterion(
            scaled_diff,  # Input
            torch.zeros_like(scaled_diff)  # Required target argument
        )
        
        # Biological variance regularization
        valid_gene_outputs = y_hat[:, self.valid_genes_mask]
        gene_std = torch.std(valid_gene_outputs, dim=0)
        self.bio_regularization = torch.mean(
            torch.abs(self.reference_variances - gene_std**2)
        )

        # Dynamic weight adjustment with epoch progression
        mse_weight = self.mse_weight * (1 + torch.sigmoid(torch.tensor(self.current_epoch/1000 - 5)))
        spearman_weight = self.base_spearman_weight * (1 - torch.sigmoid(torch.tensor(self.current_epoch/1000 - 5)))

        return (
            0.5 * self.cov_loss +
            mse_weight * self.raw_mse +
            spearman_weight * self.spearman_loss +
            self.var_weight * self.bio_regularization
        )


class ResidualBlock(nn.Module):
    def __init__(self, in_features, hidden_dim=2048):
        super().__init__()
        self.block = nn.Sequential(
            spectral_norm(nn.Linear(in_features, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2)
        )
        self.shortcut = spectral_norm(nn.Linear(in_features, hidden_dim)) if in_features != hidden_dim else nn.Identity()
    
    def forward(self, x):
        return self.shortcut(x) + self.block(x)

class VarianceScaleLayer(nn.Module):
    def __init__(self, reference_variances, epsilon=1e-6):
        super().__init__()
        self.register_buffer('ref_vars', reference_variances)
        self.epsilon = epsilon
        self.scale = nn.Parameter(torch.ones_like(reference_variances))
        
    def forward(self, x):
        current_vars = torch.var(x, dim=0, keepdim=True)
        scale_factor = torch.sqrt(self.ref_vars / (current_vars + self.epsilon))
        return x * scale_factor * self.scale

# Enhanced Lightning Module with Biological Monitoring -----------------------------
from lightning.pytorch import LightningModule
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR

class GeneEncoderDecoder(LightningModule):
    def __init__(self, lr=3e-5, 
                 gene_covariance=None, 
                 regularization_strength=0.1, 
                 spearman_weight=1000):
        super().__init__()

        # Biologically-Constrained Decoder [FIX]
        self.valid_gene_count = int(torch.sum(gene_covariance['valid_genes']))
        assert self.valid_gene_count > 10, "Insufficient valid genes for normalization"
                
        # In the encoder definition:
        self.encoder = nn.Sequential(
            nn.Flatten(),
            ResidualBlock(32*32*3, hidden_dim=4096),
            nn.Linear(4096, 2048),  # Final encoder output: 2048-dim
            nn.LayerNorm(2048),
            nn.GELU(),
            nn.Dropout(0.3)
        )
        
        # In the decoder definition (FIXED):
        self.decoder = nn.Sequential(
            ResidualBlock(2048, hidden_dim=2048),  # Changed input dimension from 1024 to 2048
            spectral_norm(nn.Linear(2048, self.valid_gene_count)),
            VarianceScaleLayer(
                reference_variances=gene_covariance['variances'],
                epsilon=1e-6
            )
        )
        self.lr = lr
        self.gene_covariance = gene_covariance
        self.lossFn = HybridLoss(
            gene_covariance=gene_covariance,  # From diagnosis-specific preparation
            regularization_strength=regularization_strength,
            spearman_weight=spearman_weight
        )
        
        # Biological Monitoring [8]
        self.register_buffer('gene_means', torch.zeros(self.valid_gene_count))
        self.register_buffer('gene_vars', torch.ones(self.valid_gene_count))

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def loss_fn(self, y_hat, y):
        return self.lossFn(y_hat, y, self.gene_covariance)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.decoder(self.encoder(x))

        # Add numerical sanity checks
        if torch.any(torch.isnan(y_hat)):
            self.log("nan_detected", 1.0, prog_bar=True)
            return None  # Skip problematic batch

        # Update Biological Statistics [8]
        with torch.no_grad():
            self.gene_means = 0.9 * self.gene_means + 0.1 * y_hat.mean(dim=0)
            self.gene_vars = 0.9 * self.gene_vars + 0.1 * y_hat.var(dim=0)
        
        # Gradient Preconditioning [4][9]
        for param in self.parameters():
            if param.grad is not None:
                grad_norm = torch.norm(param.grad)
                param.grad = torch.where(
                    grad_norm > 0.1,
                    param.grad * 0.1 / (grad_norm + 1e-8),
                    param.grad
                )
        
        loss = self.loss_fn(y_hat, y)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.decoder(self.encoder(x))  # Automatic no_grad in validation
        
        # Biological variance preservation
        current_vars = y_hat.var(dim=0)
        var_ratio = (current_vars / torch.clamp(self.gene_vars, min=1e-4)).median()
        
        # Covariance structure validation
        centered = y_hat - y_hat.mean(dim=0, keepdim=True)
        cov = (centered.T @ centered) / (y_hat.shape[0] - 1 + 1e-6)
        cov = torch.clamp(cov, -1e4, 1e4)
        
        # Covariance correlation calculation
        cov_corr = torch.corrcoef(torch.stack([
            cov.flatten(),
            self.gene_covariance['cov'].flatten()
        ]))[0,1]
    
        # Essential metrics
        mse = nn.MSELoss()(y_hat, y)
        spearman = -self.lossFn.spearman_loss
        
        # Biological constraint checks
        self.log_dict({
            "val_mse": mse,
            "val_spearman": spearman,
            "val_cov_corr": torch.nan_to_num(cov_corr, nan=0.0),
            "val_var_ratio": torch.clamp(var_ratio, 0.1, 10.0),
            "val_loss": self.loss_fn(y_hat, y)  # No detach needed - automatic in val
        }, prog_bar=True)
        
        # Adaptive stopping condition
        if mse < 0.15 and spearman > 0.5:
            self.log("target_metrics_met", 1.0)

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.decoder(self.encoder(x))  # Automatic no_grad in test_step
        
        # Biological covariance validation
        centered = y_hat - y_hat.mean(dim=0, keepdim=True)
        cov = (centered.T @ centered) / (y_hat.shape[0] - 1 + 1e-6)
        cov = torch.clamp(cov, -1e4, 1e4)
        
        # Handle covariance dimension matching
        ref_cov = self.gene_covariance['cov'][:cov.shape[0], :cov.shape[1]]  # Ensure dimensional alignment
        cov_corr = torch.corrcoef(torch.stack([
            cov.flatten(),
            ref_cov.flatten()
        ]))[0,1]
    
        # Biological variance preservation
        current_vars = y_hat.var(dim=0)
        var_ratio = (current_vars / torch.clamp(self.gene_vars, min=1e-4)).median()
    
        # Log metrics with enhanced stability
        self.log_dict({
            "test_spearman": -self.lossFn.spearman_loss,
            "test_cov_corr": torch.nan_to_num(cov_corr, nan=0.0),
            "test_var_ratio": torch.clamp(var_ratio, 0.1, 10.0),
            "test_loss": self.loss_fn(y_hat, y)  # No need for detach() - handled by Lightning
        }, prog_bar=True)

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=500)
        return [optimizer], [scheduler]

# Enhanced Trainer Configuration ---------------------------------------------------
from lightning.pytorch.callbacks import Callback, ModelCheckpoint, LearningRateMonitor
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import WandbLogger
import wandb, os, glob
from set_random_seeds import set_random_seeds
from ActualDataModule import ActualDataModule
from ResetEarlyStopping import ResetEarlyStopping

class BiologicalMetrics(Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        """Update loss function epoch counter"""
        pl_module.lossFn.current_epoch = trainer.current_epoch
        
        # Perform comprehensive biological validation every 10 epochs
        if trainer.current_epoch % 10 == 0:
            self._validate_gene_distribution(pl_module)
    
    def _validate_gene_distribution(self, pl_module):
        """Biological variance preservation check"""
        current_vars = pl_module.gene_vars
        ref_vars = pl_module.gene_covariance['variances']
        
        # Add numerical stability checks
        ref_vars = torch.clamp(ref_vars, min=1e-4, max=1e4)
        var_ratio = (current_vars / ref_vars).median()
        
        pl_module.log("bio_var_ratio", var_ratio)
    
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Log granular biological metrics"""
        biological_metrics = {
            "gene_var_mean": pl_module.gene_vars.mean(),
            "active_genes": pl_module.gene_covariance['valid_genes'].sum().float()
        }
        trainer.logger.log_metrics(biological_metrics)


def bind_trainer(diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance):
    def trainer():
        with wandb.init() as run:
            set_random_seeds()
            torch.backends.cudnn.benchmark = run.config.cudnn_benchmark
            torch.set_float32_matmul_precision(run.config.float32_matmul_precision)
            
            dgn = run.config.diagnosis
            mask = diagnosis_mask[dgn]
            images, genes, genecov = X_train_diagnosis[dgn], y_train_diagnosis[dgn], gene_covariance[dgn]
            
            run.name = f"genes_{run.config.diagnosis}_lr_{run.config.lr}"

            dm = ActualDataModule(images, genes, 
                                batch_size=run.config.batch_size,
                                train_split=run.config.train_split,
                                val_split=run.config.val_split)
            dm.prepare_data()

            model = GeneEncoderDecoder(
                lr=run.config.lr,
                gene_covariance=genecov,
                regularization_strength=run.config.regularization_strength,
                spearman_weight=run.config.spearman_weight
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

            # Resume from checkpoint
            ckpt_pattern = f"checkpoints/genes_{run.config.diagnosis}*/best-*.ckpt"
            ckpt_files = glob.glob(ckpt_pattern)
            ckpt_path = max(ckpt_files, key=os.path.getctime) if ckpt_files else None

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
                    LearningRateMonitor(logging_interval='step'),
                    BiologicalMetrics(),
                ]
            )

            pltrainer.fit(model, datamodule=dm, ckpt_path=ckpt_path)
            pltrainer.test(model, datamodule=dm, ckpt_path=ckpt_path)

    return trainer

if __name__ == "__main__":
    trainer = bind_trainer(diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance)
    sweep_id = wandb.sweep(sweep_config, project="gene-encoder-decoder")
    wandb.agent(sweep_id, trainer)
wandb.finish()
