import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from torchvision import transforms
import torch.nn.functional as F
import os
from sklearn.model_selection import train_test_split
from InvertedResidual import InvertedResidual
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, ChainedScheduler, ExponentialLR

# https://claude.ai/chat/7f90c7d3-5e45-4f1b-a13f-4ba124300e4e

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

import numpy as np
from scipy.stats import rankdata

def hard_spearman_validation(y_pred, y_true):
    cell_count = len(y_true)
    weight_on_cells = np.ones(cell_count) / cell_count
    rank_A = rankdata(y_true, axis=1)
    rank_B = rankdata(y_pred, axis=1)
    corrs_cell = (
        np.multiply(rank_A - np.mean(rank_A, axis=1, keepdims=True), rank_B - np.mean(rank_B, axis=1, keepdims=True)).mean(axis=1)
        / (np.std(rank_A, axis=1) * np.std(rank_B, axis=1))
    )
    corrs_cell[np.isnan(corrs_cell)] = 0
    return np.sum(weight_on_cells * corrs_cell)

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
    def __init__(self, output_dim=320):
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
            self._make_layer(96, 160, 3, 2),
            self._make_layer(160, 320, 1, 1),
            nn.Conv2d(320, output_dim, 1, stride=1, padding=0, bias=False),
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

class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, use_attention=False):
        super().__init__()
        
        # Main convolutional path
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.GELU()

        # Downsample layer
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

        # Attention mechanism
        self.attention = None
        self.attn_norm = None
        if use_attention:
            self.attention = nn.MultiheadAttention(out_channels, 4)
            self.attn_norm = nn.LayerNorm(out_channels)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        if self.downsample:
            identity = self.downsample(x)
            
        out += identity
        out = self.relu(out)
        
        if self.attention:
            out = out.permute(2, 0, 1)  # [seq_len, batch, features]
            attn_out, _ = self.attention(out, out, out)
            out = self.attn_norm(attn_out + out)
            out = out.permute(1, 2, 0)  # Back to [batch, features, seq_len]
            
        return out

class ResNetDecoder(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_rate=0.3):
        super().__init__()
        # Expanded input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 2048),
            nn.GELU(),
            nn.Linear(2048, 1024),
            nn.LayerNorm(1024)
        )
        
        # Enhanced convolutional blocks
        self.conv1 = nn.Conv1d(1, 512, kernel_size=9, stride=2, padding=4)
        self.bn1 = nn.BatchNorm1d(512)
        
        # Modified layer dimensions
        self.layer1 = self._make_layer(512, 512, 4, use_attention=True)
        self.layer2 = self._make_layer(512, 1024, 4, stride=2)
        self.layer3 = self._make_layer(1024, 2048, 4, stride=2)
        self.layer4 = self._make_layer(2048, 4096, 4, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.rank_projection = nn.Sequential(
            nn.Linear(4096, 2048),
            nn.LayerNorm(2048),
            nn.GELU(),
            nn.Dropout(dropout_rate)
        )
        
        # Modified skip connection components
        self.identity_proj = nn.Linear(input_dim, 512)
        self.final = nn.Linear(2048 + 512, 1024)
        self.projection = nn.Linear(1024, output_dim)
        
        # Adaptive skip connection parameter
        self.skip_scale = nn.Parameter(torch.ones(1))  # Changed from fixed 0.5
        self._initialize_weights()

    def _initialize_weights(self):
        # Initialize convolutional layers
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                
        # Orthogonal initialization for final layers
        nn.init.orthogonal_(self.final.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.orthogonal_(self.projection.weight, gain=nn.init.calculate_gain('linear'))
        
        # Initialize identity projection and skip scale
        nn.init.xavier_uniform_(self.identity_proj.weight)
        nn.init.constant_(self.skip_scale, 0.65)  # Initialize closer to original value

    def _make_layer(self, in_channels, out_channels, num_blocks, stride=1, use_attention=False):
        layers = [ResidualBlock1D(in_channels, out_channels, stride, use_attention)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock1D(out_channels, out_channels, 1, use_attention))
        return nn.Sequential(*layers)

    def forward(self, x):
        identity = self.identity_proj(x)
        x = self.input_proj(x)
        x = x.unsqueeze(1)
        
        x = F.gelu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x).flatten(1)
        x = self.rank_projection(x)
        x = torch.cat([x, identity], dim=1)
        x = self.final(x)
        
        # Modified output with adaptive scaling
        return torch.sigmoid(self.skip_scale) * self.projection(x)
        
class GeneExpressionAutoencoder(nn.Module):
    def __init__(self,  gene_covariance, decoder_input_dim=320, decoder_output_dim=460):
        super().__init__()
        self.encoder = CustomEncoder(decoder_input_dim)
        self.decoder = ResNetDecoder(decoder_input_dim, decoder_output_dim)
        self.mse_loss_fn = nn.MSELoss()
        
        # Initialize normalization buffers
        self.register_buffer('data_mean', torch.zeros(3))
        self.register_buffer('data_std', torch.ones(3))
        
        # Verify decoder structure
        if not hasattr(self.decoder, 'input_proj') or len(self.decoder.input_proj) < 1:
            raise ValueError("Decoder missing required input_proj component")

        self.register_buffer('gene_cov_orig', torch.tensor(gene_covariance, dtype=torch.float32))
        self.min_eigen = nn.Parameter(torch.tensor(0.3))  # Learnable bounds
        self.max_eigen = nn.Parameter(torch.tensor(3.0))

    def update_covariance(self):
        with torch.no_grad():
            # Get original covariance matrix in double precision
            cov_f64 = self.gene_cov_orig.to(torch.float64)
            
            # Symmetrize and regularize
            cov_f64 = 0.5 * (cov_f64 + cov_f64.T) + 1e-3 * torch.eye(
                cov_f64.size(0),  # Dimension from covariance matrix
                device=cov_f64.device,  # Match device
                dtype=torch.float64
            )
            
            # Eigen decomposition
            L, Q = torch.linalg.eigh(cov_f64)
            
            # Dynamic eigenvalue clamping
            min_val = 0.3 + 0.2 * (1 - self.current_epoch/self.num_epochs)
            max_val = 3.0 - 1.0 * (self.current_epoch/self.num_epochs)
            L_clamped = torch.clamp(L, min=min_val, max=max_val)
            
            # Reconstruct regularized covariance matrix
            reconstructed = Q @ torch.diag(L_clamped) @ Q.T
            
            # Store as float32 for training stability
            self.gene_cov = torch.nan_to_num(
                reconstructed.to(torch.float32),
                nan=0.0, posinf=3.0, neginf=-3.0
            )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def spearman_correlation_loss(self, y_pred, y_true):
        # Dynamic regularization strength
        reg_strength = 1.0 - 0.9*(self.current_epoch/self.num_epochs)  # 1.0→0.1
        return -soft_spearman_validation(y_pred, y_true, reg_strength)

    def combined_loss(self, y_pred, y_true):
        # Phase-aware initialization (warmup first 5% of training)
        training_progress = self.current_epoch / self.num_epochs
        init_phase = min(1.0, 10 * training_progress)  # 0-10% of training
    
        # Stabilized residual calculation
        target_std = y_true.std(dim=0) + 1e-2
        pred_std = y_pred.std(dim=0) + 1e-2
        combined_std = torch.sqrt(0.5*(target_std**2 + pred_std**2))
        
        residuals = (y_pred - y_true) / combined_std
        residuals = residuals.clamp(-3.0, 3.0) * init_phase  # Gradually increase range
    
        # Covariance conditioning with precision control
        self.gene_cov = 0.5 * (self.gene_cov + self.gene_cov.T)
        penalty_term = (residuals.to(torch.float64) @ self.gene_cov.to(torch.float64)) * residuals.to(torch.float64)
        
        # Dynamic biological penalty clamping
        clamp_max = 3.0 + 2.0*(1 - init_phase)  # Start at 5.0, decay to 3.0
        self.biological_penalty = torch.clamp(penalty_term.mean(), -clamp_max, clamp_max).to(torch.float32)
    
        # Phase-dependent loss components
        self.mse_loss = self.mse_loss_fn(y_pred, y_true)
        spearman_loss = self.spearman_correlation_loss(y_pred, y_true)
        self.spearman_corr = -spearman_loss.clamp(-1.0, 1.0)
    
        # Gradual loss weighting
        bio_weight = 0.1 * init_phase  # Ramp up from 0 to 0.3
        mse_weight = 1.0 - 0.7*init_phase  # Start dominant, then reduce
        
        # Stabilized orthogonality constraint
        gene_emb = F.normalize(self.decoder.final.weight, p=2, dim=1)
        cov = torch.mm(gene_emb, gene_emb.T)
        identity = torch.eye(cov.size(0), device=cov.device)
        ortho_weight = 0.001 * (init_phase ** 0.5)  # Smooth ramp-up
        self.ortho_loss = ortho_weight * torch.norm(cov * (1 - identity), p='nuc')
    
        # Rank alignment with warmup
        if training_progress > 0.1:  # Only activate after 10% of training
            soft_reg_strength = 0.1 + 0.3*training_progress
            soft_ranks = soft_rank(y_pred, soft_reg_strength)
            with torch.no_grad():
                hard_ranks = torch.tensor(
                    rankdata(y_pred.detach().cpu().numpy(), axis=1),
                    device=y_pred.device,
                    dtype=torch.float32
                )
            rank_align = F.mse_loss(soft_ranks, hard_ranks)
        else:
            rank_align = torch.tensor(0.0, device=y_pred.device)
    
        return (
            mse_weight * self.mse_loss +
            bio_weight * self.biological_penalty +
            self.ortho_loss +
            0.2 * rank_align * min(1.0, 10*(training_progress-0.1))
        )

    def fit(self, X, y, batch_size=512, num_epochs=100, log_dir='./resources', flavor='all'):
        self.num_epochs = num_epochs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        # Data handling
        self.data_mean = torch.tensor(X.mean(axis=(0,1,2)), device=self.device)
        self.data_std = torch.tensor(X.std(axis=(0,1,2)), device=self.device)
        
        # Dataset preparation
        X_train, X_test, y_train, y_test = train_test_split(
            X, 
            y, 
            test_size=0.2, 
            random_state=42   # Reproducibility
        )
        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_train).permute(0,3,1,2).float(),
                         torch.from_numpy(y_train).float()),
            batch_size=batch_size, shuffle=True
        )
        test_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_test).permute(0,3,1,2).float(),
                         torch.from_numpy(y_test).float()),
            batch_size=batch_size
        )    
        
        # Optimizer configuration
        optimizer = optim.AdamW(self.parameters(), lr=5e-4, betas=(0.95, 0.999))
        warmup = LinearLR(optimizer, start_factor=0.01, total_iters=20)
        decay = CosineAnnealingLR(optimizer, T_max=num_epochs-40, eta_min=1e-5)
        scheduler = ChainedScheduler([warmup, decay])
        scaler = torch.amp.GradScaler(enabled=True)

        # Training loop with enhanced gradient control
        total_batches = len(train_loader)
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            self.eval()  # Enter evaluation mode for covariance update
            with torch.no_grad():
                self.update_covariance()
            self.train()
            epoch_loss = 0.0
            for batch_idx, (X_batch, y_batch) in enumerate(train_loader, 1):
                X_batch = transforms.Normalize(self.data_mean, self.data_std)(X_batch.to(self.device))
                y_batch = y_batch.to(self.device)

                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    y_pred = self(X_batch)
                    loss = self.combined_loss(y_pred, y_batch)

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                
                # Value-based gradient clipping
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
                if batch_idx < 20:  # Allow early exploration
                    for p in self.decoder.parameters():
                        if p.grad is not None: 
                            p.grad *= 1.5
                
                scaler.step(optimizer)
                scaler.update()
                
                # Metrics collection
                epoch_loss += loss.item()

                # Batch logging
                current_lr = optimizer.param_groups[0]['lr']
                print(f"\nBatch {batch_idx}/{total_batches}. Loss: {loss.item():.4f} | MSE: {self.mse_loss.item():.4f} | Spearman: {self.spearman_corr.item():.4f}")
                print(f"BioPenalty: {self.biological_penalty.item():.1f} | Ortho Loss: {self.ortho_loss.item():.4f} | LR: {current_lr:.2e}")
                
                # Gradient monitoring
                with torch.no_grad():
                    grads = [p.grad.abs().max().item() 
                            for p in self.parameters() 
                            if p.grad is not None]
                    max_grad = max(grads) if grads else 0.0
                    print(f"Max grad: {max_grad:.6f}")
            scheduler.step()
            
            # Validation
            self.eval()
            test_preds, test_targets = [], []
            with torch.no_grad():
                for X_batch, y_batch in test_loader:
                    X_batch = transforms.Normalize(self.data_mean, self.data_std)(X_batch.to(self.device))
                    test_preds.append(self(X_batch).cpu())
                    test_targets.append(y_batch.cpu())
        
            # Metrics calculation
            test_preds = torch.cat(test_preds).numpy()
            test_targets = torch.cat(test_targets).numpy()
            hard_spearman = hard_spearman_validation(test_preds, test_targets)
            
            # Logging
            avg_loss = epoch_loss / len(train_loader)
            print(f"\n\nEPOCH {epoch+1}/{num_epochs}: Train Loss: {avg_loss:.4f} | Hard Spearman: {hard_spearman:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}\n")
        
            # Checkpointing
            self.save_weights(log_dir, epoch+1, flavor, hard_spearman)
        
    def predict(self, X_batch):
        self.eval()
        with torch.no_grad():
            X_batch = X_batch.permute(0,3,1,2) if X_batch.shape[1] != 3 else X_batch
            X_batch = transforms.Normalize(self.data_mean, self.data_std)(X_batch.to(self.device).float())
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
        return self
