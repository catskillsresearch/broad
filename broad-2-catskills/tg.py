from ActualDataModule import ActualDataModule
from ResetEarlyStopping import ResetEarlyStopping
from covariance_aware_loss import covariance_aware_loss
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import Callback, ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import WandbLogger
from mean_square_error import mean_square_error
from omegaconf import OmegaConf
from read_assets_from_h5 import read_assets_from_h5
from relabel import relabel
from set_random_seeds import set_random_seeds
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR
import numpy as np
import torch, wandb, os, glob, math
import torch.nn as nn
from torch.nn.utils.spectral_norm import spectral_norm as sn
import torch.nn.functional as F
from average_spearman_correlation import average_spearman_correlation

# Enhanced Gene Expression Prediction Pipeline with Biological Validation
spectral_norm = lambda module: sn(module, eps=1e-6)  # Add epsilon protection

# Configuration and Data Loading --------------------------------------------------

config = OmegaConf.load('resources/config.yaml')
diagnoses = ['UC_I', 'UC_NI', 'DC']

# Enhanced Training Configuration --------------------------------------------------
sweep_config = {
    "method": "grid",
    "metric": {"name": "val_spearman", "goal": "maximize"},
    "parameters": {
        "diagnosis": {"values": diagnoses[0:1]},
        "precision": {"value": "16-mixed"},
        "cudnn_benchmark": {"values": [True]},
        "batch_size": {"values": [64]},  # Test different batch sizes
        "max_epochs": {"value": 100000},
        "lr": {"values": [1e-4]},  # Test higher learning rates
        "gradient_clip_val": {"values": [0.5]},
        "train_split": {"value": 0.8},
        "val_split": {"value": 0.1},
        "float32_matmul_precision": {"values": ["high"]},
        "temperature": {"values": [0.1]},  # Wider temperature range
        "spearman_weight": {"values": [1000]},
    }
}

assets, _ = read_assets_from_h5(config.all_h5_balanced_train_fn)
X_train = assets['img']

from load_adata import load_adata
y_train = load_adata(config.all_h5ad_balanced_train_fn, normalize=config.normalize).values
labels = assets['barcode'][:, 0]
labels = np.vectorize(lambda x: x.decode('utf-8').split('_x')[0])(labels)

labels = np.vectorize(relabel)(labels)
diagnosis_mask = {label: labels == label for label in diagnoses}

# Enhanced Input Validation with Biological Checks ---------------------------------
assert not np.isnan(X_train).any(), "NaN values found in training images"
assert not np.isinf(y_train).any(), "Inf values found in training labels"
assert y_train.shape[1] == 460, "Gene count mismatch with biological expectations"

X_train_diagnosis = {diagnosis: X_train[mask] for diagnosis, mask in diagnosis_mask.items()}
y_train_diagnosis = {diagnosis: y_train[mask] for diagnosis, mask in diagnosis_mask.items()}

# Biologically-Informed Covariance Calculation -------------------------------------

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

def kendall_tau(x, y):
    n = x.size(0)
    rank_x = soft_rank(x)
    rank_y = soft_rank(y)
    concordant = torch.sum(torch.sign(x[:, None] - x[None, :]) == torch.sign(y[:, None] - y[None, :]))
    return (2 * concordant - n * (n - 1)) / (n * (n - 1))

class DynamicWeightedLoss(nn.Module):
    def __init__(self, num_losses):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(num_losses))
    
    def forward(self, losses):
        return sum(w * l for w, l in zip(F.softmax(self.weights, dim=0), losses))

def eye_like(input_tensor):
    n = input_tensor.size(0)
    m = input_tensor.size(1) if input_tensor.dim() > 1 else n
    return torch.eye(n, m, dtype=input_tensor.dtype, device=input_tensor.device)

class HybridLoss(nn.Module):
    def __init__(self, gene_covariance, temperature, spearman_weight):
        super().__init__()
        # Initialize base parameters
        self.temperature = temperature
        self.spearman_weight = spearman_weight
        self.current_epoch = 0
        
        # Biological reference initialization
        self.register_buffer('reference_cov', gene_covariance['cov'] + 1e-4 * eye_like(gene_covariance['cov']))
        self.register_buffer('valid_genes_mask', gene_covariance['valid_genes'])
        self.register_buffer('reference_variances', gene_covariance['variances'])
        
        # Loss components
        self.mse_criterion = nn.MSELoss()
        self.alpha = 0.5  # Covariance loss weight
        self.beta = 1.0   # Variance preservation weight
        
    def forward(self, y_hat, y):
        # Gene selection mask
        valid_y_hat = y_hat[:, self.valid_genes_mask]
        valid_y = y[:, self.valid_genes_mask]
        
        # Covariance preservation
        model_cov = torch.cov(valid_y_hat.T) + 1e-6 * torch.eye(valid_y_hat.shape[1], device=device)
        self.cov_loss = F.mse_loss(model_cov, self.reference_cov)
        
        # Spearman correlation
        self.spearman_loss = -average_spearman_correlation(valid_y_hat, valid_y, self.temperature)
        
        # Variance preservation
        model_vars = torch.var(valid_y_hat, dim=0)
        self.var_loss = F.mse_loss(model_vars, self.reference_variances)

        # MSE
        self.mse_loss = F.mse_loss(y_hat, y)
         
        # Weighted combination
        self.total_loss = (
            self.alpha * self.cov_loss +
            self.spearman_weight * self.spearman_loss +
            self.beta * self.var_loss + 
            self.mse_loss
        )
        return {
            "val_loss": self.total_loss,
            "cov_loss": self.cov_loss,
            "spearman_loss": self.spearman_loss,
            "var_loss": self.var_loss,
            "mse_loss": self.mse_loss
        }

class ResidualBlock(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.block = nn.Sequential(
            spectral_norm(nn.Linear(in_features, out_features)),
            nn.LayerNorm(out_features),
            nn.GELU(),
            nn.Dropout(0.2)
        )
        self.shortcut = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()
    
    def forward(self, x):
        return self.block(x) + self.shortcut(x)
        
class GeneBlockDropout(nn.Module):
    def __init__(self, gene_covariance, drop_prob=0.2, block_size=5):
        super().__init__()
        self.gene_covariance = gene_covariance
        self.drop_prob = drop_prob
        self.block_size = block_size

    def forward(self, x):
        if not self.training:
            return x

        batch_size, num_features = x.size()
        mask = torch.rand(batch_size, num_features // self.block_size, device=x.device) > self.drop_prob
        mask = mask.repeat_interleave(self.block_size, dim=1)[:, :num_features]
        
        # Apply covariance-based dropout
        cov_mask = torch.mm(
            mask.float(), 
            self.gene_covariance[:mask.size(1), :mask.size(1)]  # Ensure dimensional match
        )
        cov_mask = (cov_mask > 0).float()
        
        return x * cov_mask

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

class EnhancedRankAwareAttention(nn.Module):
    def __init__(self, input_dim, num_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_heads,
            batch_first=True
        )
        self.norm = nn.LayerNorm(input_dim)
        self.ffn = nn.Sequential(
            nn.Linear(input_dim, 4*input_dim),
            nn.GELU(),
            nn.Linear(4*input_dim, input_dim)
        )

    def forward(self, x):
       
        x = x.unsqueeze(1)  # [batch, 1, features]
        
        # Attention processing
        attn_out, _ = self.attn(x, x, x)
        x = self.norm(attn_out + x)
        
        # FFN processing
        ffn_out = self.ffn(x)
        return self.norm(ffn_out + x).squeeze(1)

class VariancePreserver(nn.Module):
    def __init__(self, reference_variances):
        super().__init__()
        self.register_buffer('ref_vars', reference_variances)
        
    def forward(self, x):
        # Standardize outputs
        current_vars = torch.var(x, dim=0, keepdim=True)
        scale_factor = torch.sqrt((self.ref_vars + 1e-6) / (current_vars + 1e-6))
        return x * scale_factor

class RankAttentionWrapper(nn.Module):
    def __init__(self, attention_module):
        super().__init__()
        self.attention_module = attention_module

    def forward(self, x):
        #print("RankAttentionWrapper input shape:", x.shape)
        output = self.attention_module(x)
        #print("RankAttentionWrapper output shape:", output.shape)
        return output
        
class RankPreservingLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, dim)
    
    def forward(self, x):
        #print("RankPreservingLayer input shape:", x.shape)
        x_sorted, _ = torch.sort(x, dim=-1)
        x_transformed = self.fc(x)
        x_transformed_sorted, _ = torch.sort(x_transformed, dim=-1)
        output = x_transformed + (x_sorted - x_transformed_sorted)
        #print("RankPreservingLayer output shape:", output.shape)
        return output

class GeneEncoderDecoder(LightningModule):
    def __init__(self, lr=3e-5, gene_covariance=None, temperature=0.1, spearman_weight=1000):
        super().__init__()
        self.valid_gene_count = int(torch.sum(gene_covariance['valid_genes']))
        assert self.valid_gene_count > 10, "Insufficient valid genes for normalization"
        
        self.encoder = nn.Sequential(
            nn.Flatten(),
            ResidualBlock(32*32*3, 4096),
            nn.Linear(4096, 2048),
            nn.LayerNorm(2048),
            nn.GELU(),
            nn.Dropout(0.3)
        )
        
        self.var_preserver = VariancePreserver(gene_covariance['variances'])
        
        # Modified decoder
        self.decoder = nn.Sequential(
            ResidualBlock(2048, 4096),
            EnhancedRankAwareAttention(4096),
            ResidualBlock(4096, 2048),
            spectral_norm(nn.Linear(2048, self.valid_gene_count)),
            self.var_preserver
        )
                
        self.lr = lr
        self.gene_covariance = gene_covariance
        self.lossFn = HybridLoss(
            gene_covariance=gene_covariance,
            temperature=temperature,
            spearman_weight=spearman_weight
        )
        
        self.register_buffer('gene_means', torch.zeros(self.valid_gene_count))
        self.register_buffer('gene_vars', torch.ones(self.valid_gene_count))

        for name, param in self.named_parameters():
            if 'weight_u' in name:  # Spectral norm parameters
                torch.nn.init.orthogonal_(param.data)
                param.data.clamp_(min=1e-6)

    def forward(self, x):
        #print("Input shape:", x.shape)
        encoded = self.encoder(x)
        #print("Encoded shape:", encoded.shape)
        decoded = self.decoder(encoded)
        #print("Decoded shape:", decoded.shape)
        return decoded

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        losses = self.lossFn(y_hat, y)
        self.log_dict({f'train_{key}': losses[key] for key in losses}, prog_bar=True)
        return losses['val_loss']

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        losses = self.lossFn(y_hat, y)
        self.log_dict({f'val_{key}': losses[key] for key in losses}, prog_bar=True)
        return losses['val_loss']

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x) # Automatic no_grad in test_step
        losses = self.lossFn(y_hat, y)
        self.log_dict({f'test_{key}': losses[key] for key in losses}, prog_bar=True)
        return losses['val_loss']

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=500)
        return [optimizer], [scheduler]

    def on_after_backward(self):
        for name, param in self.named_parameters():
            if torch.isnan(param.grad).any():
                print(f"NaN gradient in {name}")

# Enhanced Trainer Configuration ---------------------------------------------------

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
                temperature=run.config.temperature,
                spearman_weight=run.config.spearman_weight
            )
            checkpoint_callback = ModelCheckpoint(
                monitor="val_val_loss",
                mode="min",
                save_top_k=1,
                dirpath=f"checkpoints/{run.name}/",
                filename="best-{epoch:02d}-{val_loss:.2f}",
                auto_insert_metric_name=False
            )
            early_stop_callback = ResetEarlyStopping(
                monitor="val_val_loss",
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
                # detect_anomaly=True, 
                precision=run.config.precision,
                gradient_clip_val=run.config.gradient_clip_val,
                gradient_clip_algorithm="norm",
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
