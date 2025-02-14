import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
from torch.linalg import eigh
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.checkpoint import checkpoint
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only

def soft_rank(tensor, regularization_strength=1.0):
    """
    Compute soft ranks using a differentiable approximation.
    
    Args:
        tensor: Input tensor of shape (N,)
        regularization_strength: Controls smoothness of the approximation
    
    Returns:
        Soft ranks tensor of shape (N,)
    """
    N = tensor.shape[-1]
    # Compute pairwise differences
    diff = tensor.unsqueeze(-2) - tensor.unsqueeze(-1)  # Shape: (..., N, N)
    
    # Apply smooth approximation of step function
    soft_compare = torch.sigmoid(diff / regularization_strength)
    
    # Sum over comparisons to get approximate ranks (starts from 0)
    soft_ranks = soft_compare.sum(dim=-1)
    
    return soft_ranks

def differentiable_spearmanr(X, Y, regularization_strength=1.0):
    """
    Differentiable approximation of Spearman's rank correlation for each row.
    
    Args:
        X, Y: Input tensors of shape (M, N)
        regularization_strength: Controls softness of ranking (higher is more relaxed)
    
    Returns:
        A tensor of shape (M,) containing the Spearman correlation coefficients
    """
    # Ensure inputs are on the same device and type
    device = X.device
    X, Y = X.float().to(device), Y.float().to(device)
    
    # Compute soft ranks for each row
    ranks_X = torch.stack([soft_rank(row, regularization_strength) for row in X])
    ranks_Y = torch.stack([soft_rank(row, regularization_strength) for row in Y])
    
    # Compute Pearson correlation on soft ranks
    mean_X, mean_Y = ranks_X.mean(dim=1), ranks_Y.mean(dim=1)
    cov_XY = ((ranks_X - mean_X.unsqueeze(1)) * (ranks_Y - mean_Y.unsqueeze(1))).mean(dim=1)
    std_X = ranks_X.std(dim=1, unbiased=False)
    std_Y = ranks_Y.std(dim=1, unbiased=False)
    
    return cov_XY / (std_X * std_Y + 1e-6)

def hard_spearman_validation(y_pred_np, y_true_np):

    cell_count = len(y_true_np)
    weight_on_cells = np.ones(cell_count) / cell_count
    
    # Ranking implementation remains identical to original
    rank_A = rankdata(y_true_np, axis=1)
    rank_B = rankdata(y_pred_np, axis=1)
    
    # Original correlation calculation preserved
    mean_A = np.mean(rank_A, axis=1, keepdims=True)
    mean_B = np.mean(rank_B, axis=1, keepdims=True)
    
    numerator = np.multiply(rank_A - mean_A, rank_B - mean_B).mean(axis=1)
    denominator = np.std(rank_A, axis=1) * np.std(rank_B, axis=1)
    
    corrs_cell = numerator / denominator
    corrs_cell = np.nan_to_num(corrs_cell, 0)  # Safer NaN handling
    
    # Return as torch tensor to maintain device compatibility
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.tensor(
        np.sum(weight_on_cells * corrs_cell),
        device=device  # Maintain original device context
    )

def soft_rank(tensor, regularization_strength=0.45):
    """
    Compute soft ranks using a differentiable approximation.
    
    Args:
        tensor: Input tensor of shape (N,)
        regularization_strength: Controls smoothness of the approximation
    
    Returns:
        Soft ranks tensor of shape (N,)
    """
    diff = tensor.unsqueeze(-1) - tensor.unsqueeze(-2)  # [batch, N, N]
    soft_ranks = torch.sigmoid(diff / regularization_strength).sum(dim=-1)  # [batch, N]
    return soft_ranks

def soft_spearman_validation(y_pred, y_true, regularization_strength=0.45):
    """
    Differentiable approximation of Spearman's rank correlation for a batch.

    Args:
        y_pred: Predicted tensor of shape (batch_size, num_features)
        y_true: Ground truth tensor of shape (batch_size, num_features)
        regularization_strength: Controls softness of ranking (higher is more relaxed)

    Returns:
        A scalar representing the batchwise Spearman correlation.
    """
    ranks_pred = soft_rank(y_pred, regularization_strength)
    ranks_true = soft_rank(y_true, regularization_strength)
    
    # Compute mean and standard deviation for ranks (per-sample)
    mean_pred = ranks_pred.mean(dim=1, keepdim=True)
    mean_true = ranks_true.mean(dim=1, keepdim=True)
    std_pred = ranks_pred.std(dim=1, unbiased=False, keepdim=True)
    std_true = ranks_true.std(dim=1, unbiased=False, keepdim=True)
    
    # Compute covariance and Spearman correlation per sample
    cov = ((ranks_pred - mean_pred) * (ranks_true - mean_true)).mean(dim=1)
    spearman_per_sample = cov / (std_pred.squeeze() * std_true.squeeze() + 1e-4)

    # Average across the batch to match `hard_spearman_validation` aggregation
    return spearman_per_sample.mean()

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        layers = []
        if expand_ratio != 1:
            layers.append(nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class SpatialAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels//8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels//8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
        
    def forward(self, x):
        batch_size, C, H, W = x.size()
        proj_query = self.query_conv(x).view(batch_size, -1, H*W).permute(0,2,1)
        proj_key = self.key_conv(x).view(batch_size, -1, H*W)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        proj_value = self.value_conv(x).view(batch_size, -1, H*W)
        
        out = torch.bmm(proj_value, attention.permute(0,2,1))
        out = out.view(batch_size, C, H, W)
        return self.gamma * out + x

class CustomEncoder(nn.Module):
    def __init__(self, output_dim=256):
        super().__init__()
        layers = [
            nn.Conv2d(3, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            self._make_layer(32, 16, 1, 1),
            self._make_layer(16, 24, 2, 2),
            self._make_layer(24, 32, 3, 2),
            self._make_layer(32, 64, 4, 2),
            self._make_layer(64, 96, 3, 1),
            self._make_layer(96, 128, 3, 2),
            self._make_layer(128, 256, 1, 1),  # Adjusted output dimension
            nn.Conv2d(256, output_dim, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU6(inplace=True),
            SpatialAttention(output_dim),
            nn.AdaptiveAvgPool2d(1)
        ]
        self.features = nn.Sequential(*layers)
        
    def _make_layer(self, inp, oup, num_blocks, stride):
        layers = [InvertedResidual(inp, oup, stride, 6)]
        for _ in range(1, num_blocks):
            layers.append(InvertedResidual(oup, oup, 1, 6))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        return self.features(x).flatten(1)

class PyTorchMemoryEfficientAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=64):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        # Projection matrices with reduced parameters
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.contiguous().view(t.size(0), -1, self.heads, t.size(-1) // self.heads), qkv)
        
        q = q.transpose(1, 2) * self.scale
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False
        )

        attn_output = attn_output.transpose(1, 2).reshape(x.shape)
        return self.to_out(attn_output)

class MemoryEfficientResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None, use_attention=False):
        super().__init__()
        # Convolutional layers
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # Attention and activation
        self.downsample = downsample
        self.attention = PyTorchMemoryEfficientAttention(
            dim=out_channels,
            heads=4,
            dim_head=64
        ) if use_attention else None
        self.gelu = nn.GELU()

        # Initialize weights properly
        self._init_weights()

    def _init_weights(self):
        # Initialize conv layers with He initialization for ReLU
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv2.weight, mode='fan_out', nonlinearity='relu')
        
        # Initialize attention weights if present
        if self.attention:
            nn.init.normal_(self.attention.to_qkv.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.attention.to_out.weight, mean=0.0, std=0.02)

        # Initialize downsample layers
        if self.downsample:
            nn.init.kaiming_normal_(self.downsample[0].weight, nonlinearity='relu')

    def forward(self, x):
        identity = x
        x = self.gelu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        
        if self.downsample:
            identity = self.downsample(identity)
            
        x += identity
        x = self.gelu(x)
        
        if self.attention:
            x = x.permute(0, 2, 1)
            x = self.attention(x)
            x = x.permute(0, 2, 1)
            
        return x

class ResNetDecoder(nn.Module):
    def __init__(self, input_dim=256, output_dim=460, dropout_rate=0.3):
        super().__init__()
        # Memory-optimized input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 768),
            nn.GELU(),
            nn.Linear(768, 384),
            nn.LayerNorm(384)
        )
        
        # Corrected convolutional parameters
        self.conv1 = nn.Conv1d(1, 192, kernel_size=8, stride=2, padding=3)  # Adjusted kernel size
        self.bn1 = nn.BatchNorm1d(192)
        self.gelu = nn.GELU()
        
        # Dimensionally aligned layers
        self.layer1 = self._make_layer(192, 256, 3, use_attention=True)
        self.layer2 = self._make_layer(256, 384, 3, stride=2)
        self.layer3 = self._make_layer(384, 768, 3, stride=2)
        self.layer4 = self._make_layer(768, 1152, 2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        
        # Projection layers
        self.rank_projection = nn.Sequential(
            nn.Linear(1152, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Dropout(dropout_rate)
        )
        
        # Skip connections
        self.identity_proj = nn.Linear(input_dim, 192)
        self.final = nn.Linear(768 + 192, 384)
        self.projection = nn.Linear(384, output_dim)
        
        # Initialization
        self.skip_scale = nn.Parameter(torch.ones(1))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        nn.init.orthogonal_(self.projection.weight)
        nn.init.constant_(self.skip_scale, 0.5)

    def _make_layer(self, in_channels, out_channels, num_blocks, stride=1, use_attention=False):
        layers = []
        downsample = None
        
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
            
        layers.append(
            MemoryEfficientResidualBlock(
                in_channels, out_channels,
                stride=stride,
                downsample=downsample,
                use_attention=use_attention
            )
        )
        
        for _ in range(1, num_blocks):
            layers.append(
                MemoryEfficientResidualBlock(out_channels, out_channels)
            )
            
        return nn.Sequential(*layers)

    def forward(self, x):
        identity = self.identity_proj(x)
        x = self.input_proj(x).unsqueeze(1)  # [batch, 1, 384]
        
        # Critical dimensional alignment
        x = self.conv1(x)  # Now [batch, 192, 192]
        x = self.gelu(self.bn1(x))
        
        # Sequential processing with memory management
        layers = [self.layer1, self.layer2, self.layer3, self.layer4]
        for i, layer in enumerate(layers):
            x = checkpoint(layer, x, use_reentrant=True, preserve_rng_state=False)
            if i % 2 == 0:
                torch.cuda.empty_cache()
                
        x = self.avgpool(x).squeeze(-1)
        x = self.rank_projection(x)
        x = torch.cat([x, identity], dim=1)
        x = self.final(x)
        return torch.sigmoid(self.skip_scale) * self.projection(x)

class GeneExpressionAutoencoder(pl.LightningModule):

    def __init__(self, gene_covariance, decoder_input_dim=256, decoder_output_dim=460):
        super().__init__()
        self.encoder = CustomEncoder(decoder_input_dim)
        self.decoder = ResNetDecoder(decoder_input_dim, decoder_output_dim)
        self.mse_loss_fn = nn.MSELoss()
        self.min_eigen = nn.Parameter(torch.tensor(0.3))  
        self.max_eigen = nn.Parameter(torch.tensor(3.0))
        self.num_epochs = None  # To be set during training
        
        # Initialize normalization buffers
        self.register_buffer('data_mean', torch.zeros(3))
        self.register_buffer('data_std', torch.ones(3))
        
        # Verify decoder structure
        if not hasattr(self.decoder, 'input_proj') or len(self.decoder.input_proj) < 1:
            raise ValueError("Decoder missing required input_proj component")
        
        self.register_buffer('gene_cov_orig', torch.tensor(gene_covariance, dtype=torch.float32))
        self.register_buffer('gene_cov', torch.zeros_like(self.gene_cov_orig))

        self.update_covariance()
        self.use_checkpoint = True  # Toggle for memory/speed tradeoff
        self.automatic_optimization = False  # Disable auto-optimization
        
    def update_covariance(self):
        with torch.no_grad():
            # Use float32 operations with stability controls
            cov = self.gene_cov_orig.clone()
            cov = 0.5 * (cov + cov.T) + 1e-3 * torch.eye(
                cov.size(0), 
                device=cov.device,
                dtype=torch.float32  # Maintain float32 [6]
            )
            # Use more memory-efficient decomposition
            L, Q = torch.linalg.eigh(cov)  # Native float32 support
            L_clamped = torch.clamp(L, min=0.4, max=2.8)
            self.gene_cov.copy_(Q @ torch.diag(L_clamped) @ Q.T)
            del L, Q, L_clamped  # Explicit cleanup [10]


    def forward(self, x):
        return self.decoder(self.encoder(x))

    def spearman_correlation_loss(self, y_pred, y_true):
        # Dynamic regularization strength
        reg_strength = 1.5 - 1.4*(self.current_epoch/self.num_epochs) 
        return -soft_spearman_validation(y_pred, y_true, reg_strength)

    def combined_loss(self, y_pred, y_true):
        # Simplified loss components
        self.mse_loss = self.mse_loss_fn(y_pred, y_true)
        
        # Reactivated biological penalty
        residuals = (y_pred - y_true) / y_true.std()
        penalty = (residuals @ self.gene_cov) * residuals
        self.bio_penalty = penalty.mean().clamp(-2.5, 2.5)
        
        # Focused rank alignment
        self.spearman_loss = self.spearman_correlation_loss(y_pred, y_true)
        
        return 0.7*self.mse_loss + 0.3*self.bio_penalty + 0.2*self.spearman_loss

    def normalize(self, x):
        return ((x - self.data_mean.view(1, 3, 1, 1)) / (self.data_std.view(1, 3, 1, 1) + 1e-8)).to(torch.float16)
        

    def training_step(self, batch, batch_idx):
        x, y = batch
        x = self.normalize(x)

        opt = self.optimizers()
        opt.zero_grad()

        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            y_pred = self(x)
            loss = self.combined_loss(y_pred, y)

        self.manual_backward(loss)

        self.clip_gradients(
            opt, 
            gradient_clip_val=1.5,  # Your original value
            gradient_clip_algorithm="norm"  # Or "value"
        )

        # Calculate total gradient norm manually
        total_norm = 0.0
        for p in self.parameters():
            if p.grad is not None:
                param_norm = p.grad.detach().norm(2.0)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5

        self.log("grad_norm", total_norm)

        opt.step()

        self.log("train_mse", self.mse_loss.detach().item())

        return loss.detach()  # Prevent reference cycles

    @torch.no_grad()  # Critical for preventing gradient accumulation [16]
    def validation_step(self, batch, batch_idx):
        x, y = batch
        x = self.normalize(x)
        
        y_pred = self(x)
        loss = self.combined_loss(y_pred, y)
        
        self.log("val_loss", loss, on_step=False, on_epoch=True)
        self.log("val_mse", self.mse_loss, on_step=False, on_epoch=True)
        self.log("val_spearman", -self.spearman_loss, on_step=False, on_epoch=True)
        
        # Save predictions and targets for epoch end processing
        self.val_preds.append(y_pred.cpu().detach()) 
        self.val_targets.append(y.cpu().detach())
        
        return y_pred, y

    def on_validation_epoch_start(self):
        # Initialize lists to store predictions and targets
        self.val_preds = []
        self.val_targets = []

    def on_validation_epoch_end(self):
        # Process in chunks
        chunk_size = 5000
        spearman_sum = 0

        for i in range(0, len(self.val_preds), chunk_size):
            pred_chunk = torch.cat(self.val_preds[i:i+chunk_size])
            target_chunk = torch.cat(self.val_targets[i:i+chunk_size])
            spearman_sum += hard_spearman_validation(
                pred_chunk.cpu().numpy(),
                target_chunk.cpu().numpy()
            )
            del pred_chunk, target_chunk

        torch.cuda.empty_cache()
        self.log("val_hard_spearman", spearman_sum / len(self.val_preds))

    def on_train_epoch_start(self):
        self.eval()  # Enter evaluation mode for covariance update
        with torch.no_grad():
            self.update_covariance()
        self.train()
        
    def on_fit_start(self):
        # Directly use precomputed stats from setup
        self.data_mean = self.data_mean.to(self.device)
        self.data_std = self.data_std.to(self.device)

        # Initialize validation buffers
        self.num_epochs = self.trainer.max_epochs
        self.val_preds = []
        self.val_targets = []

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=3e-4, betas=(0.95, 0.99))
        scheduler = CosineAnnealingLR(optimizer, T_max=self.num_epochs, eta_min=1e-5)
        return [optimizer], [scheduler]

    @torch.no_grad()
    def predict(self, X_batch):
        self.eval()
        X_batch = X_batch.to(self.device).float()
        X_batch = (X_batch - self.data_mean.view(1, 1, 1, 3)) / (self.data_std.view(1, 1, 1, 3) + 1e-8)
        return self(X_batch).cpu().numpy()

    def save_weights(self, log_dir, epoch, flavor, metric):
        """Custom weight saving with metadata embedding"""
        os.makedirs(log_dir, exist_ok=True)
        filename = f"{flavor}_{metric:.6f}.pt"
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.state_dict(),
            'gene_cov': self.gene_cov.cpu(),
            'data_mean': self.data_mean,
            'data_std': self.data_std,
            'hard_spearman': metric
        }, os.path.join(log_dir, filename))
    
    def load_weights(self, path):
        """Advanced weight loading with architecture validation"""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(path, map_location=self.device)
        
        # Check architecture compatibility
        current_state = self.state_dict()
        loaded_state = checkpoint['model_state_dict']
        
        # Handle partial loading
        for name, param in loaded_state.items():
            if name not in current_state:
                print(f"Warning: {name} not found in model architecture")
                continue
            if current_state[name].shape != param.shape:
                print(f"Shape mismatch for {name}: {param.shape} vs {current_state[name].shape}")
                continue
            current_state[name].copy_(param)
        
        # Load supplementary parameters
        self.gene_cov = checkpoint['gene_cov'].to(self.device)
        self.data_mean = checkpoint['data_mean'].to(self.device)
        self.data_std = checkpoint['data_std'].to(self.device)
        print('loaded', path)

        for name, param in self.named_parameters():
            if not param.requires_grad:
                print(f"Parameter {name} is frozen!")

        return self

import torch
import warnings
warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`")
from GeneExpressionAutoencoder import GeneExpressionAutoencoder
from glob import glob
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

def fit(model, X, y, batch_size=512, num_epochs=100, log_dir='./resources', flavor='all'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("X shape", X.shape)
    print("y shape", y.shape)
    
    # Calculate stats BEFORE training starts
    model.data_mean = torch.tensor(X.mean(axis=(0,1,2)), device=device)
    model.data_std = torch.tensor(X.std(axis=(0,1,2)), device=device)
    print("model.data_mean shape", model.data_mean.shape)
    print("model.data_std shape", model.data_std.shape)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision('medium')
    model.to(device)
    model.train()

    # Assuming X and y are your data and labels
    X_train, X_test, y_train, y_test = train_test_split(
        X, 
        y, 
        test_size=0.2 # , random_state=42   # Reproducibility
    )
    print('batch_size', batch_size)
    # Prepare datasets and data loaders
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train).permute(0,3,1,2).float(),  # Channel-first
                     torch.from_numpy(y_train).float()),
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2  # Lower from default        
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test).permute(0,3,1,2).float(),  # Channel-first
                     torch.from_numpy(y_test).float()),
        batch_size=batch_size,
        num_workers=8
    )

    # Define logger and checkpoint callback
    logger = TensorBoardLogger('logs', name='gene_expression')
    checkpoint_callback = ModelCheckpoint(
        monitor='val_hard_spearman',
        mode='max',
        save_top_k=3,
        verbose=True
    )

    # Define trainer
    trainer = Trainer(
        max_epochs=100,
        logger=logger,
        callbacks=[checkpoint_callback],
        accelerator='cuda',
        devices=1,
        precision='16-mixed'
    )

    # Train model
    trainer.fit(model, train_loader, test_loader)

def train_me(config, X, y, genecov, diagnosis='UC_NI', batch_size=2000, lr=9.8e-4, num_epochs=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('diagnosis', diagnosis)
    print('num_epochs', num_epochs)
    print('lr', lr)
    try:
        model = list(sorted(glob(f'resources/decoder_*{diagnosis}_*.pt')))[-1]
        loss = model.split('_')[-1].replace('.pt','')
        epoch = f'{diagnosis}_{loss}'
        print('rho', loss)
    except:
        epoch = diagnosis

    model_fn = f'resources/{diagnosis}_0.294351.pt'
    gan = GeneExpressionAutoencoder(genecov)
    # print(gan)
    try:
        gan.load_weights(model_fn).to(device).eval()
    except:
        pass
        
    fit(gan, X, y, batch_size=batch_size, num_epochs=num_epochs, flavor=diagnosis)

if __name__ == "__main__":
    from omegaconf import OmegaConf
    from hydra import hydra
    config = OmegaConf.load('resources/config.yaml')
    diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance = hydra(config)
    for diagnosis in diagnoses[2:]:
        mask = diagnosis_mask[diagnosis]
        X, y, genecov = X_train_diagnosis[diagnosis], y_train_diagnosis[diagnosis], gene_covariance[diagnosis]
        train_me(config, X, y, genecov, diagnosis, num_epochs=1, batch_size=1170)
