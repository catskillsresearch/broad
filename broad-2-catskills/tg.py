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
        "batch_size": {"values": [2000, 4000]},  # Reduced from 8000
        "lr": {"values": [2e-5, 5e-5]},
        "gradient_clip_val": {"values": [0.2, 0.5]},
        "base_temp": {"values": [0.3, 0.5, 0.7]},
        "initial_reg_strength": {"values": [0.3, 0.5]},
        "final_reg_strength": {"values": [0.05, 0.1]},
        "reg_transition_epochs": {"values": [5, 20, 25, 50, 100, 200]},
        "gap_penalty_scale": {"values": [0.5, 1.0]},  # Was hardcoded as 0.1
        "hard_constraint_threshold": {"values": [0.3, 0.4]},  # Was hardcoded at 0.4              
        "diagnosis": {"values": diagnoses[0:1]},
        "precision": {"values": ["32-true"]},
        "cudnn_benchmark": {"values": [True]},
        "max_epochs": {"value": 1000},
        "train_split": {"value": 0.8},
        "val_split": {"value": 0.1},
        "float32_matmul_precision": {"values": ["high"]},
    }
}

sweep_config = {
    "method": "grid",
    "metric": {"name": "train_loss", "goal": "minimize"},
    "parameters": {
        "batch_size": {"values": [2000]},  # Reduced from 8000
        "lr": {"values": [2e-5]},
        "gradient_clip_val": {"values": [0.2]},
        "base_temp": {"values": [0.3]},
        "initial_reg_strength": {"values": [0.3]},
        "final_reg_strength": {"values": [0.05]},
        "reg_transition_epochs": {"values": [5]},
        "gap_penalty_scale": {"values": [0.5]},  # Was hardcoded as 0.1
        "hard_constraint_threshold": {"values": [0.3]},  # Was hardcoded at 0.4              
        "diagnosis": {"values": diagnoses[0:1]},
        "precision": {"values": ["32-true"]},
        "cudnn_benchmark": {"values": [True]},
        "max_epochs": {"value": 1},
        "train_split": {"value": 0.8},
        "val_split": {"value": 0.1},
        "float32_matmul_precision": {"values": ["high"]},
    }
}

from torch import nn
from covariance_aware_loss import covariance_aware_loss
from mean_square_error import mean_square_error
from soft_spearman_validation_loss import soft_spearman_validation_loss

class BioAttentiveResBlock(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.Linear(512, in_features),
            nn.Sigmoid()
        )
        self.res_path = nn.Sequential(
            nn.Linear(in_features, 2048),
            nn.BatchNorm1d(2048),
            nn.GELU(),
            nn.Linear(2048, in_features),
            nn.BatchNorm1d(in_features)
        )
        
    def forward(self, x):
        attn_weights = self.attention(x)
        return x + attn_weights * self.res_path(x)

class AdaptiveGenomicLoss(nn.Module):
    def __init__(self, base_temp=0.5):
        super().__init__()
        self.reg_params = nn.Parameter(torch.tensor([0.3, 0.3, 0.4]))  # [mse, cov, spearman]
        self.temp = base_temp
        self.huber = nn.HuberLoss(reduction='mean', delta=1.0)
        self.register_buffer('global_step', torch.tensor(0))
        
    def forward(self, y_hat, y, gene_cov):
        # Update temperature annealing with sample-based progression
        self.temp = 0.5 + 0.5 * torch.sigmoid(self.global_step/1000)
        self.global_step += y.shape[0]  # Track total samples processed
        
        # Robust regression components
        mse = self.huber(y_hat, y)
        cov_loss = covariance_aware_loss(y_hat, y, gene_cov)
        
        # Differentiable ranking approximation
        rank_loss = 1 - (2 * torch.cosine_similarity(
            y_hat.argsort(dim=0).float(), 
            y.argsort(dim=0).float(), 
            dim=0
        ).mean())
        
        # Constrain parameters to probability simplex
        reg_weights = torch.softmax(self.reg_params, dim=0)
        
        return (reg_weights[0] * mse +
                reg_weights[1] * cov_loss +
                reg_weights[2] * rank_loss * self.temp)

class AdaptiveRegularizationScheduler:
    def __init__(self, 
                 initial_strength=0.5, 
                 final_strength=0.1,
                 transition_epochs=100):
        self.initial = initial_strength
        self.final = final_strength
        self.transition = max(transition_epochs, 10)
        self.step_size = (initial_strength - final_strength) / transition_epochs
    
    def __call__(self, epoch):
        current = self.initial - self.step_size * min(epoch, self.transition)
        return torch.tensor(current, dtype=torch.float32)

from lightning.pytorch import LightningModule
from soft_spearman_validation import soft_spearman_validation
from hard_spearman_validation import hard_spearman_validation
from mean_square_error import mean_square_error
from torch.optim import AdamW
import torch.nn.functional as F
from torch.optim.lr_scheduler import OneCycleLR

class GeneEncoderDecoder(LightningModule):
    def __init__(self, lr=5e-5, 
                 gene_covariance=None, 
                 initial_reg_strength=0.5,  # Start high for stability
                 final_reg_strength=0.1,     # End low for precision
                 reg_transition_epochs=100,
                 base_temp=0.5,
                 gap_penalty_scale=1.0,
                 hard_constraint_threshold=0.4):
        super().__init__()
        self.reg_scheduler = AdaptiveRegularizationScheduler(
            initial_strength=initial_reg_strength,
            final_strength=final_reg_strength,
            transition_epochs=reg_transition_epochs
        )
        self.gene_covariance = gene_covariance 
        self.save_hyperparameters()
        self.gap_penalty_scale = gap_penalty_scale
        self.hard_constraint_threshold = hard_constraint_threshold
        
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, 1024),  # Project first
            BioAttentiveResBlock(1024),  # Now matches input dim
            nn.Linear(1024, 768)
        )
                
        self.decoder = nn.Sequential(
            # Final BioAttentive Block (768 -> 1024)
            BioAttentiveResBlock(768),
            nn.Linear(768, 460),
            nn.Softplus()
        )

        self.loss_fn = AdaptiveGenomicLoss(
            base_temp=base_temp  # Remove other parameters
        )
        
    def configure_optimizers(self):
        optimizer = AdamW([
            {'params': self.encoder.parameters()},
            {'params': self.decoder.parameters()},
            {'params': self.loss_fn.parameters(), 'lr': 1e-3}  # Higher LR for loss params
        ], lr=2e-5, weight_decay=1e-5)
        
        scheduler = OneCycleLR(
            optimizer, 
            max_lr=5e-5,
            total_steps=self.trainer.estimated_stepping_batches,
            pct_start=0.3
        )
        return [optimizer], [scheduler]
        
    def training_step(self, batch, batch_idx):
        # Update regularization strength each epoch
        current_epoch = self.current_epoch
        reg_strength = self.reg_scheduler(current_epoch)
             
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        
        # Modified soft_spearman_validation call
        soft_spear = soft_spearman_validation(
            y_hat, y, 
            regularization_strength=reg_strength
        )
  
        loss = self.loss_fn(y_hat, y, self.gene_covariance)
        
        # Add these logging lines
        self.log("loss_weights/mse", self.loss_fn.reg_params[0], prog_bar=False)
        self.log("loss_weights/cov", self.loss_fn.reg_params[1], prog_bar=False)
        self.log("loss_weights/spearman", self.loss_fn.reg_params[2], prog_bar=False)
        self.log("hyperparams/temperature", self.loss_fn.temp, prog_bar=True)
        self.log("hyperparams/reg_strength", reg_strength)
        self.log("train_loss", loss, prog_bar=True)  # In training_step
        return loss

    @property
    def current_epoch(self):
        return self.trainer.current_epoch

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        
        # Calculate metrics
        val_loss = self.loss_fn(y_hat, y, self.gene_covariance)
        reg_strength = self.reg_scheduler(self.current_epoch)
        soft_spear = soft_spearman_validation(y_hat, y, reg_strength)
        hard_spear = hard_spearman_validation(y_hat, y)
        mse = F.mse_loss(y_hat, y)
    
        # Calculate adaptive penalty
        spearman_gap = (soft_spear - hard_spear).abs()
        
        # Progressive penalty system (FIXED ORDER)
        gap_penalty = torch.minimum(
            spearman_gap * (1 + self.current_epoch/500),
            torch.tensor(2.0)
        ) * self.gap_penalty_scale  # Now properly defined before use
        
        # Hard constraint injection after warmup
        if self.current_epoch > 50 and hard_spear < self.hard_constraint_threshold:
            hard_constraint = 2.0 * (self.hard_constraint_threshold - hard_spear)
            gap_penalty += hard_constraint
        else:
            hard_constraint = torch.tensor(0.0)
        
        # Apply total penalty
        penalized_loss = val_loss + gap_penalty
    
        # Logging (FIXED SANITY CHECK)
        if not self.trainer.sanity_checking:  # Use trainer property directly
            self.log("penalty/gap_penalty", gap_penalty)
            self.log("penalty/hard_constraint", hard_constraint)
        
        # Log metrics (FIXED TRAIN_LOSS LOGGING)
        self.log_dict({
            "val_loss": penalized_loss,
            "val_soft_spearman": soft_spear,
            "val_hard_spearman": hard_spear,
            "val_mse": mse
        }, prog_bar=True)
    
        return penalized_loss
        
    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        y_hat = y_hat.to(dtype=y.dtype)
        # Calculate metrics
        test_loss = self.loss_fn(y_hat, y, self.gene_covariance)
        reg_strength = self.reg_scheduler(self.current_epoch)
        soft_spear = soft_spearman_validation(y_hat, y, reg_strength)
        hard_spear = hard_spearman_validation(y_hat, y)
        mse = F.mse_loss(y_hat, y)
        
        # Log metrics with alignment constraints
        self.log_dict({
            "test_loss": test_loss,
            "test_soft_spearman": soft_spear,
            "test_hard_spearman": hard_spear,
            "test_mse": mse
        }, prog_bar=True)

        return test_loss

from lightning.pytorch.callbacks import Callback
class GradientNoiseCallback(Callback):
    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        for param in pl_module.parameters():
            if param.grad is not None:
                noise_scale = 0.01 * (1 - trainer.current_epoch/1000)  # Smoother decay
                noise = torch.randn_like(param.grad) * noise_scale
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
                initial_reg_strength=run.config.initial_reg_strength,
                final_reg_strength=run.config.final_reg_strength,
                reg_transition_epochs=run.config.reg_transition_epochs,
                base_temp=run.config.base_temp,
                gap_penalty_scale=run.config.gap_penalty_scale,
                hard_constraint_threshold=run.config.hard_constraint_threshold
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
                gradient_clip_val=run.config.gradient_clip_val,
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