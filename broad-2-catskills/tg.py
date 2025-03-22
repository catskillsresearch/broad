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
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR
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
        "batch_size": {"values": [3200]},  # Test different batch sizes
        "max_epochs": {"value": 100000},
        "lr": {"values": [1e-4]},  # Test higher learning rates
        "gradient_clip_val": {"values": [1.0]},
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
    def __init__(self, gene_covariance, temperature=0.5, spearman_weight=500):
        super().__init__()
        self.valid_genes_mask = gene_covariance['valid_genes']
        self.temperature = nn.Parameter(torch.tensor(temperature).clamp(min=0.01, max=1.0))  # Clamped temperature
        self.spearman_weight = spearman_weight  # Keep as fixed scalar
        
        # Regularized covariance matrix with eigen decomposition
        cov_matrix = gene_covariance['cov'] + torch.eye(gene_covariance['cov'].size(0), 
                                                      device=gene_covariance['cov'].device) * 1e-3
        L, Q = torch.linalg.eigh(cov_matrix)
        self.register_buffer('L', L.clamp_min(1e-4))
        self.register_buffer('Q', Q)
        
        # Variance stabilization with moving average
        self.register_buffer('reference_vars', gene_covariance['variances'])
        self.register_buffer('running_vars', gene_covariance['variances'].clone())
        self.var_momentum = 0.9

    def forward(self, y_hat, y):
        valid_y_hat = y_hat[:, self.valid_genes_mask]
        valid_y = y[:, self.valid_genes_mask]

        # Input stabilization
        valid_y_hat = torch.where(torch.isfinite(valid_y_hat), valid_y_hat, torch.zeros_like(valid_y_hat))
        valid_y = torch.where(torch.isfinite(valid_y), valid_y, torch.zeros_like(valid_y))

        # Stabilized MSE with input normalization
        self.mse_loss = F.mse_loss(
            (valid_y_hat - valid_y_hat.mean(0)) / (valid_y_hat.std(0) + 1e-6),
            (valid_y - valid_y.mean(0)) / (valid_y.std(0) + 1e-6)
        )

        # Regularized Spearman calculation
        with torch.no_grad():
            spearman_weight = torch.tensor(self.spearman_weight, 
                                         device=valid_y_hat.device).clamp(max=1000)
        
        self.spearman_loss = -average_spearman_correlation(
            valid_y_hat, 
            valid_y, 
            self.temperature.abs() + 0.1
        )

        # Covariance matching with preconditioned gradient
        centered_hat = valid_y_hat - valid_y_hat.mean(0)
        model_cov = centered_hat.T @ centered_hat / (centered_hat.size(0) - 1)
        
        # Project onto eigenbasis for stable comparison
        diff_cov = self.Q.T @ (model_cov - self.L.diag()) @ self.Q
        self.cov_loss = torch.norm(diff_cov, p='fro') / (2 * model_cov.size(0))

        # Adaptive variance matching
        model_vars = torch.var(valid_y_hat, dim=0)
        self.running_vars = self.var_momentum * self.running_vars + (1 - self.var_momentum) * model_vars.detach()
        self.var_loss = F.huber_loss(
            model_vars / (self.running_vars + 1e-6),
            torch.ones_like(model_vars),
            delta=0.1
        )

        # Stabilized loss combination
        total_loss = (
            0.1 * self.cov_loss +
            spearman_weight * self.spearman_loss +
            0.1 * self.var_loss +
            self.mse_loss
        )

        return {
            "val_loss": total_loss,
            "cov_loss": self.cov_loss,
            "spearman_loss": self.spearman_loss,
            "var_loss": self.var_loss,
            "mse_loss": self.mse_loss
        }

class ResidualBlock(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.block = nn.Sequential(
            nn.utils.weight_norm(nn.Linear(in_features, out_features)),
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
    def __init__(self, lr=3e-5, gene_covariance=None, temperature=0.5, spearman_weight=500):
        super().__init__()
        self.valid_gene_count = int(torch.sum(gene_covariance['valid_genes']))
        
        # Stabilized encoder
        self.encoder = nn.Sequential(
            # Add input normalization
            nn.BatchNorm2d(3),
            
            # Adjusted convolution for 32x32 RGB input
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),  # Output: [B, 16, 16, 16]
            nn.GELU(),
            
            # Add intermediate convolution
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # Output: [B, 32, 16, 16]
            nn.MaxPool2d(2),  # Output: [B, 32, 8, 8]
            nn.GELU(),
            
            nn.Flatten(),  # Output: [B, 32*8*8=2048]
            
            spectral_norm(nn.Linear(2048, 1024)),  # Adjusted input features
            nn.LayerNorm(1024),
            nn.Dropout(0.3),
            ResidualBlock(1024, 1024)
        )
        
        # Enhanced decoder with gradient stabilization
        self.decoder = nn.Sequential(
            spectral_norm(nn.Linear(1024, 2048)),
            nn.GELU(),
            nn.Dropout(0.2),
            spectral_norm(nn.Linear(2048, self.valid_gene_count)),  # First reduce to gene count
            VarianceScaleLayer(gene_covariance['variances']),  # Now matches 460 features
            nn.ELU(alpha=0.5)  # Smoother output activation
        )


        # Weight initialization with orthogonality constraints
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight)
                nn.init.zeros_(module.bias) if module.bias is not None else None
                
        self.lossFn = HybridLoss(
            gene_covariance=gene_covariance,
            temperature=temperature,
            spearman_weight=spearman_weight
        )


    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.01)  # Higher initial bias
    
    def configure_optimizers(self):
        optimizer = AdamW([
            {'params': self.encoder.parameters(), 'weight_decay': 1e-4},
            {'params': self.decoder.parameters(), 'weight_decay': 1e-5},
            {'params': self.lossFn.parameters(), 'weight_decay': 0}
        ], lr=1e-5, betas=(0.9, 0.98))  # Lower learning rate
        
        scheduler = {
            'scheduler': CosineAnnealingLR(optimizer, 
                                         T_max=10000,
                                         eta_min=1e-7),
            'interval': 'step'
        }
        return [optimizer], [scheduler]
        
    def forward(self, x):
        # Fix channel dimension order: [B, H, W, C] -> [B, C, H, W]
        x = x.permute(0, 3, 1, 2)  # Fixes channel position
        
        # Debug print (optional)
        # print("Adjusted input shape:", x.shape)  # Should be [3000, 3, 32, 32]
        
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
        y_hat = self(x) # Automatic no_grad in test_step
        losses = self.lossFn(y_hat, y)
        self.log_dict({f'test_{key}': losses[key] for key in losses}, prog_bar=True)
        return losses['val_loss']

    def on_after_backward(self):
        # Gradient stabilization with NaN protection
        with torch.no_grad():
            for param in self.parameters():
                if param.grad is not None:
                    grad = param.grad.data
                    if torch.isnan(grad).any():
                        grad.copy_(torch.randn_like(grad) * 1e-6)
                    torch.clamp_(grad, -0.1, 0.1)  # Tight gradient clipping
                    
class BiologicalMetrics(Callback):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # Log gradient stats
        grads = []
        for name, param in pl_module.named_parameters():
            if param.grad is not None:
                grad_norm = torch.norm(param.grad.data)
                grads.append(grad_norm)
                if torch.isnan(grad_norm).any():
                    print(f"NaN gradients detected in {name}")
                    param.grad.data = torch.where(torch.isnan(param.grad.data),
                                                  torch.zeros_like(param.grad.data),
                                                  param.grad.data)
        
        if grads:
            total_grad = torch.stack(grads).mean()
            pl_module.log("avg_grad_norm", total_grad)
            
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
                patience=20,  # Increased patience
                min_delta=0.005,  # Larger delta for noisy metrics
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
