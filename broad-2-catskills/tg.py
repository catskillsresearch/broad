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
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, CosineAnnealingWarmRestarts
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
        "patience": {"value": 10000},
        "cudnn_benchmark": {"values": [True]},
        "batch_size": {"values": [1000]},  # Test different batch sizes
        "max_epochs": {"value": 100000},
        "lr": {"values": [.001]},  # Test higher learning rates
        "gradient_clip_val": {"values": [100.0]},
        "train_split": {"value": 0.1},
        "val_split": {"value": 0.1},
        "float32_matmul_precision": {"values": ["high"]},
        "temperature": {"values": [0.1]},  # Wider temperature range
        "spearman_weight": {"values": [500]},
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


def log_det(A):
    return 2 * torch.sum(torch.log(torch.diagonal(torch.linalg.cholesky(A))))

class HybridLoss(nn.Module):
    def __init__(self, gene_covariance, temperature=0.5, spearman_weight=1500):
        super().__init__()
        
        # Biological covariance constraints
        self.register_buffer('valid_genes_mask', gene_covariance['valid_genes'])
        self.register_buffer('ref_vars', gene_covariance['variances'])
        biological_cov = gene_covariance['cov']
        
        # Regularized covariance matrix initialization
        reg_cov = biological_cov + torch.eye(biological_cov.size(0), 
                    device=biological_cov.device) * torch.trace(biological_cov)*1e-3
        self.register_buffer('cov_inv', torch.linalg.pinv(reg_cov))
        
        # Adaptive parameters with constrained optimization
        self.spearman_weight = nn.Parameter(torch.tensor(float(spearman_weight)), requires_grad=True)
        self.cov_weight = nn.Parameter(torch.tensor(0.01), requires_grad=True)
        
        # Variance tracking
        self.register_buffer('running_vars', gene_covariance['variances'].clone())
        self.var_momentum = 0.99
        self.num_batches_tracked = 0
        self.temperature = torch.tensor(temperature)
        
    def calculate_cov_loss(self, valid_y_hat, valid_y):
        """Biologically-constrained covariance alignment"""
        centered_hat = valid_y_hat - valid_y_hat.mean(0, keepdim=True)
        centered_target = valid_y - valid_y.mean(0, keepdim=True)
        cov_hat = (centered_hat.T @ centered_hat) / centered_hat.size(0)
        cov_target = (centered_target.T @ centered_target) / centered_target.size(0)
        return torch.norm(cov_hat - cov_target, p='fro') * self.cov_weight

    def calculate_spearman_loss(self, valid_y_hat, valid_y):
        """Differentiable rank correlation with gradient stability"""
        # Normalization with epsilon protection
        valid_y_hat = (valid_y_hat - valid_y_hat.mean(0)) / (valid_y_hat.std(0) + 1e-7)
        valid_y = (valid_y - valid_y.mean(0)) / (valid_y.std(0) + 1e-7)
        
        # Temperature-controlled ranking
        self.spearman_corr = average_spearman_correlation(
            valid_y_hat,
            valid_y,
            self.temperature.clamp(min=0.01, max=0.5)
        )
        return -self.spearman_corr * self.spearman_weight / 1000

    def calculate_var_loss(self, valid_y_hat):
        """Numerically stable variance preservation"""
        # Add NaN protection for model outputs
        valid_y_hat = torch.nan_to_num(valid_y_hat, nan=1e-3, posinf=1e3, neginf=-1e3)
        
        # Calculate current variances
        current_vars = torch.var(valid_y_hat, dim=0, unbiased=False) + 1e-3
        current_vars = current_vars.clamp(min=1e-4, max=1e4)  # Prevent exploding variances
        
        if self.training:
            self.num_batches_tracked += 1
            if self.num_batches_tracked > 100:
                self.running_vars = (
                    self.var_momentum * self.running_vars.clamp(min=1e-4, max=1e4) +
                    (1 - self.var_momentum) * current_vars.detach()
                )
        
        # Stable log calculation with bounded inputs
        log_current = torch.log(current_vars)
        log_ref = torch.log(self.running_vars.clamp(min=1e-4, max=1e4))
        
        return F.huber_loss(log_current, log_ref, delta=2.0) * 0.01

    def calculate_mse_loss(self, valid_y_hat, valid_y):
        """Precision-focused MSE with covariance awareness"""
        return F.mse_loss(valid_y_hat, valid_y) * 2.0

    def forward(self, y_hat, y):
        valid_y_hat = y_hat[:, self.valid_genes_mask]
        valid_y = y[:, self.valid_genes_mask]

        mse_loss = self.calculate_mse_loss(valid_y_hat, valid_y)
        total_loss = mse_loss
        if mse_loss < 0.22:
            spearman_loss = self.calculate_spearman_loss(valid_y_hat, valid_y)
            total_loss += spearman_loss
            if spearman_loss > 0.5:
                cov_loss = self.calculate_cov_loss(valid_y_hat, valid_y)
                var_loss = self.calculate_var_loss(valid_y_hat)
                total_loss += cov_loss + var_loss
                return {
                    "val_loss": total_loss,
                    "cov_loss": cov_loss,
                    "spearman_corr": self.spearman_corr,
                    "spearman_loss": spearman_loss,
                    "var_loss": var_loss,
                    "mse_loss": mse_loss                }
            else:
                return {
                    "val_loss": total_loss,
                    "spearman_corr": self.spearman_corr,
                    "spearman_loss": spearman_loss,
                    "mse_loss": mse_loss                }
        else:
            return {
                "val_loss": total_loss,
                "mse_loss": mse_loss            }

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, out_channels, 3, padding=1)),  # Spectral norm
            nn.BatchNorm2d(out_channels, eps=1e-3),  # Higher epsilon
            nn.GELU(),
            nn.Dropout2d(0.1)
        )
        self.shortcut = spectral_norm(nn.Conv2d(in_channels, out_channels, 1)) if in_channels != out_channels else nn.Identity()
        
        # Gradient-safe initialization
        nn.init.orthogonal_(self.block[0].weight)
        nn.init.constant_(self.block[0].bias, 0.01)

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
            self.gene_covariance['cov'][:mask.size(1), :mask.size(1)]  # Access covariance matrix
        )
        cov_mask = (cov_mask > 0).float()
        
        return x * cov_mask

class VarianceScaleLayer(nn.Module):
    def __init__(self, reference_variances, epsilon=1e-6):
        super().__init__()
        # Ensure reference variances match output gene count
        self.register_buffer('ref_vars', reference_variances)
        self.epsilon = epsilon
        self.scale = nn.Parameter(torch.ones_like(reference_variances))

    def forward(self, x):
        # Add batch dimension preservation
        current_vars = torch.var(x, dim=0, keepdim=True)  # [1, features]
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
        x = x.unsqueeze(1)
        attn_out, _ = self.attn(x, x, x)
        x = self.norm(attn_out + x)
        ffn_out = self.ffn(x)
        return self.norm(ffn_out + x).squeeze(1)

    def get_linear_layers(self):
        return [self.ffn[0], self.ffn[2]]


class VariancePreserver(nn.Module):
    def __init__(self, reference_variances, min_scale=0.5, max_scale=2.0):
        super().__init__()
        self.register_buffer('ref_vars', reference_variances)
        self.scale = nn.Parameter(torch.ones_like(reference_variances))
        self.register_buffer('scale_bounds', torch.tensor([min_scale, max_scale]))
        
    def forward(self, x):
        current_vars = torch.var(x, dim=0, keepdim=True) + 1e-6
        scale_factor = torch.sqrt(self.ref_vars / current_vars)
        scale_factor = torch.clamp(scale_factor * self.scale, 
                                 *self.scale_bounds)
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

class CovarianceAttention(nn.Module):
    def __init__(self, cov_matrix, input_dim, output_dim):
        super().__init__()
        self.register_buffer('cov_inv', torch.linalg.pinv(cov_matrix))
        self.projection = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        x_proj = self.projection(x)
        attention_scores = torch.einsum('bd,dc->bc', x_proj, self.cov_inv)
        return x_proj * F.softmax(attention_scores, dim=-1)
        
class GeneEncoderDecoder(LightningModule):
    def __init__(self, lr=1e-5, gene_covariance=None, temperature=0.5, spearman_weight=1500):
        super().__init__()
        self.valid_gene_count = int(torch.sum(gene_covariance['valid_genes']))
        self.lr = lr
        
        # Biological covariance constraints
        self.register_buffer('valid_genes_mask', gene_covariance['valid_genes'])
        self.register_buffer('ref_vars', gene_covariance['variances'])
        self.init_encoder()
        self.init_decoder(gene_covariance)
        self.init_loss_function(gene_covariance, temperature, spearman_weight)
        self.init_weights()

    def init_encoder(self):
        self.encoder = nn.Sequential(
            spectral_norm(nn.Conv2d(3, 64, 3, padding=1)),  # Increased channels
            nn.GELU(),
            ResidualBlock(64, 128),
            ResidualBlock(128, 256),  # Added extra residual block
            nn.MaxPool2d(2),
            ResidualBlock(256, 512),
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten(),
            spectral_norm(nn.Linear(512*8*8, 1024)),  # Expanded latent space
            nn.LayerNorm(1024),
            nn.Dropout(0.3)  # Reduced dropout
        )
        
    def init_decoder(self, gene_covariance):
        self.decoder = nn.Sequential(
            RankAttentionWrapper(EnhancedRankAwareAttention(1024)),
            spectral_norm(nn.Linear(1024, 1024)),
            nn.GELU(),
            RankPreservingLayer(1024),
            CovarianceAttention(gene_covariance['cov'], input_dim=1024, output_dim=460),
            nn.Dropout(0.4),
            spectral_norm(nn.Linear(460, 460)),
            RankPreservingLayer(460),
            spectral_norm(nn.Linear(460, self.valid_gene_count)),
            VariancePreserver(gene_covariance['variances'])
        )
        
    def init_loss_function(self, gene_covariance, temperature, spearman_weight):
        # Biological loss function
        self.lossFn = HybridLoss(
            gene_covariance=gene_covariance,
            temperature=temperature,
            spearman_weight=spearman_weight
        )

    def init_weights(self):
        for layer in self.decoder:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                nn.init.constant_(layer.bias, 0.01)
            elif isinstance(layer, EnhancedRankAwareAttention):
                for linear in layer.get_linear_layers():
                    nn.init.kaiming_normal_(linear.weight, mode='fan_in', nonlinearity='relu')
                    nn.init.constant_(linear.bias, 0.01)
            elif isinstance(layer, RankPreservingLayer):
                nn.init.kaiming_normal_(layer.fc.weight, mode='fan_in', nonlinearity='relu')
                nn.init.constant_(layer.fc.bias, 0.01)
                
    def configure_optimizers(self):
        optimizer = AdamW(
            [{"params": self.parameters(), "weight_decay": 1e-4}],
            lr=5e-5,  # Increased from 3e-5
            betas=(0.95, 0.99),  # Smoother momentum
            eps=1e-7
        )
            
        scheduler = {
            "scheduler": CosineAnnealingWarmRestarts(
                optimizer,
                T_0=100,
                T_mult=1,
                eta_min=1e-7
            ),
            "interval": "step"
        }
        return [optimizer], [scheduler]

    def on_after_backward(self):
        with torch.no_grad():
            # Per-parameter adaptive clipping
            for name, param in self.named_parameters():
                if param.grad is not None:
                    grad_norm = param.grad.norm(2).item()
                    if grad_norm > 1e3 or torch.isnan(param.grad).any():
                        param.grad.zero_()
            
            # Global clipping with adaptive threshold
            max_norm = 0.5 * (1 + self.current_epoch/1000)  # Gradually relax clipping
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        assert x.shape[1:] == torch.Size([3, 32, 32]), \
            f"Input shape error after permute: {x.shape}"
        
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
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
        y_hat = self(x)
        losses = self.lossFn(y_hat, y)
        self.log_dict({f'test_{key}': losses[key] for key in losses}, prog_bar=True)
        return losses['val_loss']


    def configure_optimizers(self):
        optimizer = AdamW(
            [{"params": self.parameters(), "weight_decay": 1e-4}],
            lr=3e-5,  # Reduced initial LR
            betas=(0.9, 0.98),  # Smoother momentum
            eps=1e-8
        )
        
        scheduler = {
            "scheduler": CosineAnnealingWarmRestarts(
                optimizer,
                T_0=100,  # Longer cycle
                T_mult=1,
                eta_min=1e-7
            ),
            "interval": "step"
        }
        return [optimizer], [scheduler]
            
    def on_after_backward(self):
        with torch.no_grad():
            # Add per-parameter gradient clipping
            for name, param in self.named_parameters():
                if param.grad is not None:
                    grad_norm = param.grad.norm(2).item()
                    if grad_norm > 1e4:  # Extreme gradient protection
                        param.grad.zero_()
            
            # Stricter global clipping
            torch.nn.utils.clip_grad_norm_(self.parameters(), 0.5)  # Reduced from 1.0
                
    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        assert x.shape[1:] == torch.Size([3, 32, 32]), \
            f"Input shape error after permute: {x.shape}"
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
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
        y_hat = self(x)
        losses = self.lossFn(y_hat, y)
        self.log_dict({f'test_{key}': losses[key] for key in losses}, prog_bar=True)
        return losses['val_loss']
            
class BiologicalMetrics(Callback):
    def on_after_backward(self, trainer, pl_module):
        grad_norms = []
        for name, param in pl_module.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.data.norm(2).item()
                grad_norms.append(grad_norm)
                pl_module.log(f"grad_norm/{name}", grad_norm)
        
        if grad_norms:
            pl_module.log("avg_grad_norm", np.mean(grad_norms))
            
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
                patience=run.config.patience,  # Increased patience
                min_delta=0.0001,  # Larger delta for noisy metrics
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
