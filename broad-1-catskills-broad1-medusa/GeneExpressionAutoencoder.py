import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from torchvision import transforms
import torch.nn.functional as F
import os
from soft_spearman_validation import soft_spearman_validation
from hard_spearman_validation import hard_spearman_validation
from sklearn.model_selection import train_test_split
from InvertedResidual import InvertedResidual
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, ChainedScheduler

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
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, 512),
            nn.LayerNorm(512)
        )
        
        self.conv1 = nn.Conv1d(1, 256, kernel_size=9, stride=2, padding=4)
        self.bn1 = nn.BatchNorm1d(256)
        
        self.layer1 = self._make_layer(256, 256, 4, use_attention=True)
        self.layer2 = self._make_layer(256, 512, 4, stride=2)
        self.layer3 = self._make_layer(512, 1024, 4, stride=2)
        self.layer4 = self._make_layer(1024, 2048, 4, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.rank_projection = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Linear(1024, 512),
            nn.Dropout(dropout_rate)
        )
        self.final = nn.Linear(512 + input_dim, output_dim)
        self.skip_scale = nn.Parameter(torch.tensor(1.0))
        # Initialize decoder weights (add this)
        self._initialize_weights()

    def _initialize_weights(self):
        # Initialize other components first
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, 
                    mode='fan_out',
                    nonlinearity='relu'
                )
                
        # Final layer initialization - REPLACE Kaiming with Orthogonal
        nn.init.orthogonal_(
            self.final.weight,
            gain=nn.init.calculate_gain('relu')  # Critical for ReLU compatibility
        )

    def _make_layer(self, in_channels, out_channels, num_blocks, stride=1, use_attention=False):
        layers = [ResidualBlock1D(in_channels, out_channels, stride, use_attention)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock1D(out_channels, out_channels, 1, use_attention))
        return nn.Sequential(*layers)

    def forward(self, x):
        identity = x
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
        return self.skip_scale * self.final(x)  # Add scaling
        
class GeneExpressionAutoencoder(nn.Module):
    def __init__(self, decoder_input_dim=320, decoder_output_dim=460):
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

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def spearman_correlation_loss(self, y_pred, y_true):
        return -soft_spearman_validation(y_pred, y_true, regularization_strength=0.9)

    def combined_loss(self, y_pred, y_true):
        # Label smoothing for biological targets (add this line)
        y_true = 0.85 * y_true + 0.15 * y_pred.detach()  # <-- ADD HERE
        
        # Loss components
        self.mse_loss = self.mse_loss_fn(y_pred, y_true)
        spearman_loss = self.spearman_correlation_loss(y_pred, y_true)
        self.spearman_corr = -spearman_loss
        
        # Stabilized biological penalty
        # Add feature-wise scaling before covariance multiplication
        residuals = (y_pred - y_true) / (y_true.std(dim=0) + 1e-6)
        residuals = torch.clamp(residuals, min=-3, max=3)  # Prevent outlier domination
        
        # Numerical conditioning
        y_true = y_true + 1e-6 * torch.randn_like(y_true)  # Existing noise
        self.gene_cov = self.gene_cov.to(torch.float64).clamp(min=-1e2, max=1e2)
        
        penalty_term = (residuals.to(torch.float64) @ self.gene_cov) * residuals.to(torch.float64)
        self.biological_penalty = torch.nan_to_num(penalty_term, nan=0.0).mean()
        print(f"Target range: {y_true.min().item():.3f}-{y_true.max().item():.3f}")
        
        # Adaptive loss balancing
        bio_weight = 0.5 + 0.4 * (1 - self.current_epoch/200) 
        mse_weight = 1 - bio_weight
        
        gene_emb = F.normalize(self.decoder.final.weight, p=2, dim=1)
        cov = torch.mm(gene_emb, gene_emb.T)
        # Fixed implementation
        identity = torch.eye(cov.size(0), device=cov.device)
        self.ortho_loss = 0.05 * torch.norm(cov - identity, p='fro')

        return (mse_weight * self.mse_loss +
                bio_weight * self.biological_penalty +
                0.001 * self.ortho_loss)

    def fit(self, X, y, gene_covariance, batch_size=512, num_epochs=100, log_dir='./resources', flavor='all'):
        self.num_epochs = num_epochs
        # Device initialization
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        # Gene covariance processing
        assert not np.isnan(gene_covariance).any(), "NaN values in gene covariance matrix"
        # Revised gene covariance processing with improved stabilization
        self.gene_cov = torch.tensor(gene_covariance, dtype=torch.float32, device=self.device)
        I = torch.eye(self.gene_cov.size(0), device=self.device)  # <
        # Enhanced numerical conditioning
        self.gene_cov = 0.5 * (self.gene_cov + self.gene_cov.T)  # Force symmetry
        self.gene_cov += 1e-3 * torch.eye(self.gene_cov.size(0), device=self.device)  # Increased from 1e-1
        self.gene_cov = self.gene_cov * (torch.rand_like(self.gene_cov) > 0.1).float()
        
        # High-precision decomposition with stabilization
        with torch.no_grad():
            # Convert to float64 for precise decomposition
            cov_f64 = self.gene_cov.to(torch.float64)
            L, Q = torch.linalg.eigh(cov_f64)
            
            # Eigenvalue clamping with biological constraints
            L_clipped = torch.clamp(L, min=0.8, max=3)  # Tighter than 0.5-5
            reconstructed = Q @ torch.diag(L_clipped) @ Q.T
            self.gene_cov = Q @ (torch.diag(L_clipped) + 1e-4 * I) @ Q.T
            
            # Add secondary stabilization
            reconstructed += 1e-5 * torch.eye(reconstructed.size(0), device=self.device, dtype=torch.float64)
            
            # Convert back to float32 with numerical safety
            self.gene_cov = torch.nan_to_num(
                reconstructed.to(torch.float32),
                nan=0.0, posinf=1e3, neginf=-1e3
            )
        
        # Final validation checks
        assert not torch.isnan(self.gene_cov).any(), "NaN in final covariance matrix"
        assert torch.allclose(self.gene_cov, self.gene_cov.T, atol=1e-4), "Asymmetric covariance matrix"
                
        # Data normalization setup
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
    
        optimizer = optim.AdamW(self.parameters(), lr=5e-4, weight_decay=1e-3)
        scheduler = CosineAnnealingLR(
                optimizer, 
                T_max=50,  # Reset every 50 epochs
                eta_min=1e-5
            )
        scaler = torch.amp.GradScaler('cuda', enabled=True)
    
        # Training loop
        total_batches = len(train_loader)
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            self.train()
            epoch_loss = 0.0
            grad_norms = []
            
            for batch_idx, (X_batch, y_batch) in enumerate(train_loader, 1):
                # Data preparation
                X_batch = transforms.Normalize(self.data_mean, self.data_std)(
                    X_batch.to(self.device, non_blocking=True)
                )
                y_batch = y_batch.to(self.device, non_blocking=True)
                
                # Forward pass with mixed precision
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    y_pred = self(X_batch)
                    loss = self.combined_loss(y_pred, y_batch)

                # Gradient management
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                
                # Gradient clipping
                scaler.unscale_(optimizer)  # Unscale before clipping
                with torch.no_grad():
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                                self.parameters(),
                                max_norm=0.3,
                                error_if_nonfinite=False
                            )
                                                                
                # Check for invalid gradients
                if not torch.isfinite(grad_norm):
                    print(f"Batch {batch_idx}: Invalid gradients - skipping update")
                    optimizer.zero_grad()
                    scaler.update()
                    continue

                # Optimizer step
                scaler.step(optimizer)
                scaler.update()
                
                # Scheduler step (per batch)
                scheduler.step()
                
                # Metrics collection
                epoch_loss += loss.item()
                grad_norms.append(grad_norm.item())

                # Batch logging
                current_lr = optimizer.param_groups[0]['lr']
                print(f"\nBatch {batch_idx}/{total_batches}")
                print(f"MSE: {self.mse_loss.item():.4f} | Spearman: {self.spearman_corr.item():.4f}")
                print(f"BioPenalty: {self.biological_penalty.item():.1f} | Grad Norm: {grad_norm.item():.1f}")
                print(f"Ortho Loss: {self.ortho_loss.item():.4f} | LR: {current_lr:.2e}")
                
                # Gradient monitoring
                with torch.no_grad():
                    grads = [p.grad.abs().max().item() 
                            for p in self.parameters() 
                            if p.grad is not None]
                    max_grad = max(grads) if grads else 0.0
                    print(f"Max grad: {max_grad:.6f}")
        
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
            avg_grad = np.mean(grad_norms)
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print(f"Train Loss: {avg_loss:.4f} | Grad Norm: {avg_grad:.4f}")
            print(f"Hard Spearman: {hard_spearman:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")
        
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
