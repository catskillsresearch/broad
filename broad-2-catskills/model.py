import torch
from torch import nn
import torch.nn.functional as F

class SpatialAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, 1)
        
        # Adjust the learnable parameters so that gradients are better maintained.
        self.gamma = nn.Parameter(torch.full((1,), 1.0))  # set to 1.0 instead of 0.5
        self.channel_scale = nn.Parameter(torch.ones(in_channels))
        
        # Revised downsample block using ReLU instead of GELU
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.softmax = nn.Softmax(dim=-1)
        
        # Xavier initialization for attention convolutions
        nn.init.xavier_uniform_(self.query_conv.weight)
        nn.init.xavier_uniform_(self.key_conv.weight)
        nn.init.xavier_uniform_(self.value_conv.weight)
        if self.value_conv.bias is not None:
            nn.init.constant_(self.value_conv.bias, 0.1)

    def forward(self, x):
        identity = x
        x_pool = self.downsample(x)
        batch_size, C, H, W = x.size()
        
        # Projections
        proj_query = self.query_conv(x).view(batch_size, -1, H * W).permute(0, 2, 1)
        proj_key = self.key_conv(x_pool).view(batch_size, -1, (H // 2) * (W // 2))
        # Clamp to prevent extreme values
        proj_query = proj_query.clamp(-1e3, 1e3)
        proj_key = proj_key.clamp(-1e3, 1e3)
        # Corrected attention energy calculation
        energy = torch.bmm(proj_query, proj_key) / ((proj_key.size(-1) ** 0.5) + 1e-6)
        energy = torch.nan_to_num(energy, nan=0.0, posinf=1e4, neginf=-1e4)
        attention = self.softmax(energy)
        
        # Value projection and output
        proj_value = self.value_conv(x_pool).view(batch_size, -1, (H // 2) * (W // 2))
        out = torch.bmm(proj_value, attention.permute(0, 2, 1)).view(batch_size, C, H, W)
        return self.channel_scale.view(1, -1, 1, 1) * (self.gamma * out + identity)
import torch
from torch import nn
from InvertedResidual import InvertedResidual
from SpatialAttention import SpatialAttention

# Revised CustomEncoder Module
class CustomEncoder(nn.Module):
    def __init__(self, latent_dim=256, channel_config=[128, 256]):
        super().__init__()
        if len(channel_config) < 2:
            raise ValueError("Channel config must contain at least 2 entries")
        # Improved initialization with residual scaling
        layers = [
            nn.Conv2d(3, channel_config[0], 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channel_config[0]),
            nn.GELU()  # Changed from LeakyReLU for better gradient flow
        ]
        # Add scaled residual blocks
        in_channels = channel_config[0]
        for idx, out_channels in enumerate(channel_config[1:]):
            layers += [
                self._make_layer(in_channels, out_channels, num_blocks=2, stride=2, residual_scale=1 / (idx + 1)),
                SpatialAttention(out_channels)
            ]
            in_channels = out_channels
        # Final projection with residual
        layers += [
            nn.Conv2d(channel_config[-1], latent_dim, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(latent_dim),
            nn.GELU(),  # Changed activation to GELU for consistency
            nn.AdaptiveAvgPool2d(1)
        ]
        self.features = nn.Sequential(*layers)

    def _make_layer(self, inp, oup, num_blocks, stride, residual_scale=1.0):
        layers = [InvertedResidual(inp, oup, stride=stride, expand_ratio=4, residual_scale=residual_scale)]
        for _ in range(1, num_blocks):
            layers.append(InvertedResidual(oup, oup, stride=1, expand_ratio=4, residual_scale=residual_scale))
        return nn.Sequential(*layers)

    def _init_weights(self, module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(
                module.weight,
                mode='fan_in',
                nonlinearity='leaky_relu',
                a=0.01  # Adjusted slope to avoid too aggressive gradient dampening
            )
            module.weight.requires_grad = True
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)

    def forward(self, x):
        return self.features(x).flatten(1)

import torch
import torchmetrics as tm

class MedianMSE(tm.Metric):
    def __init__(self):
        super().__init__()
        self.add_state("losses", default=torch.tensor([]), dist_reduce_fx="cat")
        
    def update(self, loss):
        # Ensure loss is 1D tensor before concatenation
        loss = loss.reshape(1) if loss.dim() == 0 else loss
        self.losses = torch.cat([self.losses, loss])

    def compute(self):
        return torch.median(self.losses) if self.losses.numel() > 0 else torch.tensor(float('nan'))import torch
from torch import nn

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio, residual_scale=1.0):
        super().__init__()
        self.stride = stride
        assert stride in [1, 2], "Stride must be 1 or 2"
        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup
        
        # Initialize residual_scale as a learnable parameter but set to 1.0
        self.residual_scale = nn.Parameter(torch.full((1,), 1.0))
        
        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(inp, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True)
            ])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1,
                      groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, oup, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(oup)
            # Note: Removed the Dropout2d layer to improve gradient flow.
        ])
        self.conv = nn.Sequential(*layers)
        
        # Squeeze-and-Excitation branch remains unchanged except for ensuring non-saturating activations
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(oup, oup // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(oup // 4, oup, kernel_size=1),
            nn.Hardsigmoid()  # Hardsigmoid is kept, as it provides gating with bounded output.
        )

    def forward(self, x):
        identity = x if self.use_res_connect else None
        out = self.conv(x)
        out = out * self.se(out)
        if identity is not None:
            return identity + self.residual_scale * out
        return out
from torch import nn

class Permute(nn.Module):
    def __init__(self, *dims):
        super().__init__()
        self.dims = dims
        
    def forward(self, x):
        return x.permute(*self.dims)from torch import nn

class Unsqueeze(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
    def forward(self, x):
        return x.unsqueeze(self.dim)import torch
from torch import nn

class MemoryEfficientResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, downsample=None, residual_scale=1.0):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.norm1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.norm2 = nn.BatchNorm1d(out_ch)
        self.downsample = downsample
        self.residual_scale = nn.Parameter(torch.tensor([residual_scale], dtype=torch.float32))  # Changed from scalar
        self.activation = nn.GELU()  # Replaced LeakyReLU

    def forward(self, x):
        identity = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.activation(x)
        x = self.conv2(x)
        x = self.norm2(x)
        
        if self.downsample:
            identity = self.downsample(identity)
            
        return self.activation(x + identity) * torch.clamp(self.residual_scale, 0.1, 2.0)
import torch
from torch.utils.checkpoint import checkpoint
from torch import nn
from Permute import Permute
from Unsqueeze import Unsqueeze
from MemoryEfficientResidualBlock import MemoryEfficientResidualBlock

class ResNetDecoder(nn.Module):
    def __init__(self, input_dim=384, output_dim=460,
                 channel_config=[128, 256, 384, 512],
                 blocks_per_layer=[2, 2, 2],
                 rank_proj_dim=256,
                 final_hidden_dim=128,
                 dropout_rate=0.2,
                 use_checkpoint=True):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.channel_config = channel_config
        self.layer_order = {
            'layer1': 1,
            'layer2': 2,
            'layer3': 3
        }
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.GELU(),  # Changed from LeakyReLU to GELU
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            Unsqueeze(1)
        )
        self.conv1 = nn.Conv1d(1, channel_config[0], kernel_size=5, stride=2, padding=2)
        self.bn1 = nn.Sequential(
            nn.BatchNorm1d(channel_config[0]),
            nn.GELU()  # Changed from LeakyReLU to GELU
        )
        self.layer1 = self._make_layer(channel_config[0], channel_config[1],
                                       blocks_per_layer[0], residual_scale=0.5)
        self.layer2 = self._make_layer(channel_config[1], channel_config[2],
                                       blocks_per_layer[1], stride=2, residual_scale=0.3)
        self.layer3 = self._make_layer(channel_config[2], channel_config[3],
                                       blocks_per_layer[2], stride=2, residual_scale=0.1)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.rank_projection = nn.Sequential(
            nn.Linear(channel_config[-1], rank_proj_dim),
            nn.BatchNorm1d(rank_proj_dim),
            nn.GELU()  # Changed activation to GELU
        )
        self.identity_proj = nn.Sequential(
            nn.Linear(input_dim, channel_config[0]),
            nn.BatchNorm1d(channel_config[0]),
            nn.GELU()  # Changed activation to GELU
        )
        self.final = nn.Sequential(
            nn.Linear(rank_proj_dim + channel_config[0], final_hidden_dim),
            nn.BatchNorm1d(final_hidden_dim),
            nn.GELU()
        )
        self.projection = nn.Linear(final_hidden_dim, output_dim)
        # Parameter validation
        assert len(channel_config) == 4, "Need 4 channel config entries"
        assert len(blocks_per_layer) == 3, "Need 3 block counts"
        self._init_weights()
        assert all([isinstance(layer, nn.Module)
                    for layer in [self.layer1, self.layer2, self.layer3]]), \
            "All decoder layers must be nn.Module instances for proper checkpointing"

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode='fan_in',
                    nonlinearity='leaky_relu',
                    a=0.3  # Adjusted slope to avoid overly aggressive gradient dampening
                )
                m.weight.requires_grad = True
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        nn.init.orthogonal_(self.projection.weight)

    def _make_layer(self, in_ch, out_ch, num_blocks, stride=1, residual_scale=1.0):
        downsample = None
        if stride != 1 or in_ch != out_ch:
            downsample = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm1d(out_ch),
                nn.GELU()  # Consistent activation function
            )
        layers = [MemoryEfficientResidualBlock(in_ch, out_ch, stride, downsample, residual_scale)]
        for _ in range(1, num_blocks):
            layers.append(MemoryEfficientResidualBlock(out_ch, out_ch, residual_scale=residual_scale))
        return nn.Sequential(*layers)

    def forward(self, x):
        identity = self.identity_proj(x)
        x = self.input_proj(x)
        # Dimension verification: input should be 3D [B, C, L]
        assert x.dim() == 3, f"Input must be 3D [B,C,L], got {x.shape}"
        x = self.conv1(x)
        x = self.bn1(x)
        # Process each layer with checkpointing if enabled; otherwise, use normal forward pass
        for layer in [self.layer1, self.layer2, self.layer3]:
            if self.training and self.use_checkpoint:
                x = checkpoint(layer, x, use_reentrant=False)
                # Verify channels using layer_order mapping
                layer_name = [name for name, mod in self.named_children() if mod is layer][0]
                expected_channel = self.channel_config[self.layer_order[layer_name]]
                assert x.size(1) == expected_channel, f"Channel mismatch: {x.size(1)} vs {expected_channel}"
            else:
                x = layer(x)
        x = self.avgpool(x).squeeze(-1)
        x = self.rank_projection(x)
        x = torch.cat([x, identity], dim=1)
        x = self.final(x)
        return self.projection(x)

import math

class RegularizationScheduler:
    def __init__(self, total_epochs, initial_strength=0.04, final_strength=0.005):
        self.total_epochs = total_epochs
        self.initial = initial_strength
        self.final = final_strength
        self.current_step = 0
        
    def get_strength(self):
        # Exponential decay from initial to final strength
        decay_progress = self.current_step / self.total_epochs
        return self.initial * math.exp(-3.0 * decay_progress) + self.final * (1 - math.exp(-3.0 * decay_progress))
        
    def step(self):
        self.current_step += 1
import torch, warnings
import pytorch_lightning as pl
from CustomEncoder import CustomEncoder
from ResNetDecoder import ResNetDecoder
from torch import nn
from fit import fit
from soft_spearman_validation import soft_spearman_validation
from torch.optim import AdamW
from RegularizationScheduler import RegularizationScheduler
from hard_spearman_validation import hard_spearman_validation
from torch.nn.utils import clip_grad_norm_
from pytorch_lightning.utilities import rank_zero_only
from MedianMSE import MedianMSE
import torch.nn.functional as F
from torch.nn.modules.module import register_module_forward_hook
warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`")

def grad_hook(module, grad_input, grad_output):
    for g in grad_input:
        if g is not None and torch.isnan(g).any():
            raise RuntimeError(f"NaN gradient in {module.__class__.__name__}")

class GeneExpressionAutoencoder(pl.LightningModule):
    def __init__(self, gene_covariance, flavor, initial_lr, 
                 decoder_input_dim=384,  
                 decoder_output_dim=460,
                 n_training_samples=36000, 
                 batch_size=615,
                 channel_config=[128, 256, 384, 512],  # Adjusted channel config
                 use_checkpoint=False                
                ):  
        super().__init__()
        self.val_median_mse = MedianMSE()
        self.val_median_mse.to(self.device)  # Add this line
        self.save_hyperparameters()  
        self.initial_lr = initial_lr
        self.flavor = flavor
        # Symmetrical encoder/decoder config
        self.encoder = CustomEncoder(
            latent_dim=decoder_input_dim,
            channel_config=channel_config  # First two entries
        )
        self.decoder = ResNetDecoder(
            input_dim=384,
            output_dim=460,
            channel_config=[128, 256, 384, 512],  # Adjusted to match encoder
            blocks_per_layer=[2, 2, 2],
            rank_proj_dim=256,
            final_hidden_dim=128,
            dropout_rate=0.2
        )
        self.encoder.apply(self._init_encoder_weights)
        self.decoder.apply(self._init_decoder_weights)

        for param in self.encoder.parameters():  # Explicitly enable gradients
            param.requires_grad = True
        
        for param in self.decoder.parameters():
            param.requires_grad = True
        
        self.mse_loss_fn = nn.MSELoss()
        self.min_eigen = nn.Parameter(torch.tensor(0.3), requires_grad=True)
        self.max_eigen = nn.Parameter(torch.tensor(3.0), requires_grad=True)
        self.num_epochs = None  # To be set during training
        
        # Initialize normalization buffers
        self.register_buffer('data_mean', torch.zeros(3))
        self.register_buffer('data_std', torch.ones(3))
        
        # Verify decoder structure
        if not hasattr(self.decoder, 'input_proj') or len(self.decoder.input_proj) < 1:
            raise ValueError("Decoder missing required input_proj component")
        
        self.register_buffer('gene_cov_orig', torch.tensor(gene_covariance, dtype=torch.float32))
        self.register_buffer('gene_cov', torch.zeros_like(self.gene_cov_orig))
        self.use_checkpoint = False  # Toggle for memory/speed tradeoff
        self.automatic_optimization = False  # Disable auto-optimization
        self.reg_scheduler = None  # Will be initialized in on_fit_start
        for layer in [self.encoder, self.decoder]:
            layer.register_full_backward_hook(grad_hook)
        
    def _init_decoder_weights(self, module):
        # Xavier init for query_conv layers in decoder
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            if hasattr(module, '_is_query_conv'):  # Add this flag during layer creation
                nn.init.xavier_uniform_(module.weight)
            elif module.weight.requires_grad:
                nn.init.kaiming_normal_(
                    module.weight, 
                    mode='fan_out',
                    nonlinearity='leaky_relu',
                    a=0.2
                )
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)
    
    def _init_encoder_weights(self, module):
        # Xavier init for query_conv in encoder's SpatialAttention
        if isinstance(module, nn.Conv2d):
            if module.kernel_size == (1,1) and module.out_channels == module.in_channels//8:
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.01)
            else:
                nn.init.kaiming_normal_(
                    module.weight,
                    mode='fan_out',
                    nonlinearity='leaky_relu',
                    a=0.3
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.01)
        elif isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(
                module.weight,
                mode='fan_out',
                nonlinearity='leaky_relu',
                a=0.3
            )
    def get_clamped_eigenvalues(self):
        return (
            torch.clamp(self.min_eigen, 0.1, 0.9),
            torch.clamp(self.max_eigen, 2.0, 5.0)
        )
        
    def forward(self, x):
        return self.decoder(self.encoder(x))

    def spearman_correlation_loss(self, y_pred, y_true):
        y_pred = (y_pred - y_pred.mean()) / (y_pred.std() + 1e-6)
        y_true = (y_true - y_true.mean()) / (y_true.std() + 1e-6)
        reg_strength = self.reg_scheduler.get_strength()
        self.log("metrics/reg_strength", reg_strength, on_step=True, on_epoch=False, prog_bar=False, logger=True)
        self.spearman_rho = soft_spearman_validation(
            y_pred, 
            y_true, 
            regularization_strength=reg_strength)
        
        # NEW: Calculate hard spearman as metric only
        with torch.no_grad():
            hard_spearman = hard_spearman_validation(
                y_pred.detach().cpu().numpy(),
                y_true.detach().cpu().numpy()
            )
            self.log("metrics/hard_spearman/train_batch",
                     hard_spearman,
                     on_step=True,
                     on_epoch=False,
                     prog_bar=False,  # Avoid clutter
                     logger=True)
    
        return -self.spearman_rho  # Differentiable loss component

    def bio_penalty_calc(self, y_pred, y_true):
        min_eigen, max_eigen = self.get_clamped_eigenvalues()
        cov = self.gene_cov_orig.clone()
        cov = (cov + cov.T) / 2  # Ensure symmetry
        cov += 1e-3 * torch.eye(cov.size(0), device=cov.device)
        L, Q = torch.linalg.eigh(cov)        
        # Use clamped values for validation safety
        L_clamped = torch.clamp(L, min=min_eigen, max=max_eigen)
        
        gene_cov = Q @ torch.diag(L_clamped) @ Q.T
        
        residuals = (y_pred - y_true) / (y_true.std(dim=0, keepdim=True) + 1e-6)
        residuals = torch.clamp(residuals, -1e3, 1e3)  # Prevent extreme values
        
        penalty = (residuals @ gene_cov) * residuals
        self.bio_penalty = penalty.mean()
        
        # Add diagnostics for eigenvalues
        self.log("eigen/raw_min", L.min())
        self.log("eigen/raw_max", L.max())
        self.log("eigen/clamped_min", L_clamped.min())
        self.log("eigen/clamped_max", L_clamped.max())

    def pairwise_ranking_loss_calc(self, y_pred, y_true):
        # Convert to normalized probabilities
        pred_probs = torch.softmax(y_pred, dim=1)
        target_probs = torch.softmax(y_true, dim=1)
        
        # ListNet-style top-1 approximation with temperature
        temperature = 0.7
        pred_top = torch.log_softmax(y_pred/temperature, dim=1)
        target_top = torch.softmax(y_true/temperature, dim=1)
        
        self.rank_loss = F.kl_div(pred_top, target_top, reduction='batchmean')
        self.log("batch_rank_loss", self.rank_loss.detach().item())
        
    def mse_loss_calc(self, y_pred, y_true):
        # Calculate MSE component
        self.mse_loss = self.mse_loss_fn(y_pred, y_true)
        self.log("train/batch/mse_loss (a.u.)", 
                 self.mse_loss.detach().item(),  # Always detach+item for safety
                 on_step=True, 
                 on_epoch=False,
                 prog_bar=False,  # Too noisy for progress bar
                 logger=True,
                 sync_dist=True,  # For multi-GPU training
                 batch_size=y_true.size(0),  # Auto-scaling in logger
                 metric_attribute="mse_loss")  # For Lightning's auto logging

    def combined_loss(self, y_pred, y_true):
        self.mse_loss_calc(y_pred, y_true)
        assert not torch.isnan(self.mse_loss), f"MSE Loss became NaN. Input stats - pred: {y_pred.mean():.2f}±{y_pred.std():.2f}, true: {y_true.mean():.2f}±{y_true.std():.2f}"
        
        self.bio_penalty_calc(y_pred, y_true) 
        assert not torch.isnan(self.bio_penalty), f"Biological penalty NaN. Gene cov eigenvalues: {torch.linalg.eigvalsh(self.gene_cov_orig)[:5]}"
        
        self.pairwise_ranking_loss_calc(y_pred, y_true)
        assert not torch.isnan(self.rank_loss), f"Ranking loss NaN. Output range: {y_pred.min():.2f}-{y_pred.max():.2f}"
        
        self.spearman_loss = self.spearman_correlation_loss(y_pred, y_true)
        assert not torch.isnan(self.spearman_loss), f"Spearman loss NaN."
        
        # Calculate and log correlation for each feature (gene)
        correlations = []
        for i in range(y_pred.shape[1]):
            pred_feature = y_pred[:, i]
            true_feature = y_true[:, i]
            corr_coef = torch.corrcoef(torch.stack([pred_feature, true_feature]))[0,1]
            correlations.append(corr_coef)
        
        avg_corr_coef = torch.mean(torch.stack(correlations))
        self.log("metrics/avg_corr_coef", avg_corr_coef)
        
        # Dynamic weighting with gradient stabilization
        progress = self.current_epoch / self.num_epochs
        warmup = min(1.0, self.current_epoch/10)  # Slower warmup
        
        # Automatic weight balancing
        w_mse = 0.1 * (1 - progress**2)
        w_spearman = 4.0 * warmup 
        w_rank = 0.3 * (0.5 + 0.5*progress)
        w_bio = 0.05 * (1 - progress)
        
        mse_scale = 1.0  # You can adjust this as needed
        spearman_scale = 1.0  # You can adjust this as needed
        
        total_loss = (w_mse * mse_scale * self.mse_loss +
                      w_spearman * spearman_scale * self.spearman_loss +
                      w_rank * self.rank_loss +
                      w_bio * self.bio_penalty)
        
        assert not torch.isnan(total_loss), f"Total loss NaN. Component breakdown: {self.mse_loss.item():.2f}, {self.spearman_loss.item():.2f}, {self.rank_loss.item():.2f}, {self.bio_penalty.item():.2f}"
        return total_loss
    
    def normalize(self, x):
        x = ((x - self.data_mean.view(1, 3, 1, 1)) / (self.data_std.view(1, 3, 1, 1) + 1e-8)).to(torch.float32)
        if torch.isnan(x).any() or torch.isinf(x).any():
            invalid_mask = torch.isnan(x) | torch.isinf(x)
            raise ValueError(f"Invalid input values detected. Positions: {invalid_mask.nonzero()}")
        return x

    def gradient_check(self):
        for name, param in self.named_parameters():
            if param.grad is None and '_eigen' not in name and 'residual_scale' not in name:
                print(f"No gradient for {name}")
                    
    def training_step(self, batch, batch_idx):
        with torch.no_grad():
            self.min_eigen.data = torch.clamp(self.min_eigen.data, 0.1, 0.9)
            self.max_eigen.data = torch.clamp(self.max_eigen.data, 2.0, 5.0)

        x, y = batch
        x = self.normalize(x)
    
        opt = self.optimizers()
        opt.zero_grad()
    
        y_pred = self(x)
        loss = self.combined_loss(y_pred, y)
        self.manual_backward(loss)  # Compute gradients FIRST
        total_norm = clip_grad_norm_(self.parameters(), max_norm=1.0)
        self.gradient_check()  # Now checks valid gradients
        opt.step()
    
        # Log learning rate after optimizer update
        current_lr = opt.param_groups[0]['lr']
        self.log("learning_rate_log10", 
                 torch.log10(torch.tensor(current_lr, device=self.device)),
                 on_step=True,
                 on_epoch=False,
                 prog_bar=True,
                 logger=True,
                 sync_dist=True)
        
        self.log("train_mse", self.mse_loss.detach().item())
    
        return loss.detach()

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        try:
            x, y = batch
            x = self.normalize(x)
            y_pred = self(x)  # Forward pass
            loss = self.combined_loss(y_pred, y)
            current_strength = self.reg_scheduler.get_strength()
            soft_spearman = soft_spearman_validation(
                y_pred, y, 
                regularization_strength=current_strength
            )
            hard_spearman = hard_spearman_validation(
                y_pred.cpu().numpy(), 
                y.cpu().numpy()
            )
        except AssertionError as e:
            self.print(f"Validation failed: {str(e)}")
            raise e  # Will stop training immediately
            
        # Store predictions/targets for epoch-end metrics
        self.val_preds.append(y_pred.detach().cpu())
        self.val_targets.append(y.detach().cpu())
        self.val_median_mse.update(self.mse_loss.detach().reshape(1))
 
        # Preserve existing logging structure
        self.log("val_loss", loss,
                 on_step=False, on_epoch=True,
                 logger=True, sync_dist=True,
                 prog_bar=True)
        
        # Updated Spearman logging
        self.log("val_soft_spearman", soft_spearman,
                 on_step=False, on_epoch=True,
                 logger=True, sync_dist=True,
                 prog_bar=False)
                 
        self.log("val_hard_spearman", hard_spearman,
                 on_step=False, on_epoch=True,
                 logger=True, sync_dist=True,
                 prog_bar=False)
        
        # Maintain original regularization strength logging
        self.log("val_reg_strength", torch.tensor(current_strength),
                 on_step=False, on_epoch=True,
                 logger=True, sync_dist=True,
                 prog_bar=False)
    
        return y_pred, y

    def on_after_backward(self):
        for name, param in self.named_parameters():
            if '_eigen' in name:
                continue
            if 'residual_scale' in name:
                continue
            if param.grad is None:
                print(f"No gradient: {name}")
            else:
                self.log(f"grad_magnitude/{name}", param.grad.norm())

    def on_validation_epoch_start(self):
        # Initialize lists to store predictions and targets
        self.val_preds = []
        self.val_targets = []

    def freeze_BN_stats(self):
        # Freeze BN stats
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                
    def unfreeze_BN_stats(self):
        # Unfreeze BN after validation
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.train()
                
    def on_validation_epoch_end(self):
        self.freeze_BN_stats()
        
        all_preds = torch.cat(self.val_preds)
        all_targets = torch.cat(self.val_targets)
        
        # Log median MSE
        median_mse = self.val_median_mse.compute()
        self.log("val/loss_components/mse_median", median_mse,
                logger=True, sync_dist=True, rank_zero_only=True)
        self.val_median_mse.reset()
        
        # Existing spearman calculation
        spearman = hard_spearman_validation(all_preds.cpu().numpy(), 
                                          all_targets.cpu().numpy())
        self.log("val_hard_spearman", spearman,
                logger=True, sync_dist=True)
        self.unfreeze_BN_stats()
        
    @rank_zero_only  # Only log on main process
    def on_train_start(self):
        """Initialize logger-dependent operations after trainer setup"""
        super().on_train_start()
        
        # Log initial eigenvalue distribution
        if self.logger:  # Safety check
            with torch.no_grad():
                self.logger.experiment.add_histogram(
                    "eigenvalues/raw_initial",
                    torch.linalg.eigvalsh(self.gene_cov_orig),
                    global_step=0
                )
                self.logger.experiment.add_histogram(
                    "eigenvalues/clamped_initial", 
                    torch.linalg.eigvalsh(self.gene_cov_orig),
                    global_step=0
                )

    def on_train_epoch_end(self):
        self.log("eigen/min", self.min_eigen, 
                prog_bar=False, logger=True, on_epoch=True)
        self.log("eigen/max", self.max_eigen,
                prog_bar=False, logger=True, on_epoch=True)

        if self.trainer.global_step % 10 == 0:
            self.gradient_check()

        # Existing logging
        current_strength = self.reg_scheduler.get_strength()
        self.log("reg_strength", current_strength,
                on_step=False, on_epoch=True, prog_bar=True)
        self.reg_scheduler.step()
        
    def on_fit_start(self):
        self.num_epochs = self.trainer.max_epochs
        self.reg_scheduler = RegularizationScheduler(
            total_epochs=self.num_epochs,
            initial_strength=0.1,  # Reduced initial strength
            final_strength=0.01     # Tighter final regularization
        )

        self.to(self.device)
        self.decoder._init_weights()  # Now device-aware

        # Directly use precomputed stats from setup
        self.data_mean = self.data_mean.to(self.device)
        self.data_std = self.data_std.to(self.device)

        # Initialize validation buffers
 
        self.val_preds = []
        self.val_targets = []

        if self.logger:  # Safety check
            self.logger.experiment.add_scalar(
                "eigen/initial_min", 
                self.min_eigen.item(),
                global_step=0
            )
            self.logger.experiment.add_scalar(
                "eigen/initial_max",
                self.max_eigen.item(),
                global_step=0
            )
            
    def configure_optimizers(self):
        # Separate parameter groups with different lr scales
        params = [
            {"params": self.encoder.parameters(), "lr": self.initial_lr},
            {"params": self.decoder.parameters(), "lr": self.initial_lr*1.5}
        ]
        optimizer = AdamW(
            [{"params": self.encoder.parameters(), "lr": self.initial_lr},
             {"params": self.decoder.parameters(), "lr": self.initial_lr * 0.8}],  # Reduced from 1.2x
            weight_decay=1e-5,
            betas=(0.9, 0.98),
            eps=1e-7  # Increased numerical stability
        )
        scheduler = {
            "scheduler": torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=[self.initial_lr*1.5, self.initial_lr*2.25],
                epochs=self.trainer.max_epochs,
                steps_per_epoch=self.trainer.estimated_stepping_batches,
                pct_start=0.25,
                div_factor=10,
                final_div_factor=25
            ),
            "interval": "step",
            "frequency": 1
        }
        return [optimizer], [scheduler]

    @torch.no_grad()
    def predict(self, X_batch):
        self.eval()
        X_batch = X_batch.to(self.device).float()
        X_batch = (X_batch - self.data_mean.view(1, 1, 1, 3)) / (self.data_std.view(1, 1, 1, 3) + 1e-8)
        return self(X_batch).cpu().numpy()



    import torch, os
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning import Trainer
from find_best_checkpoint import find_best_checkpoint

def fit(Model, X, y, genecov, flavor, initial_lr, batch_size=512, num_epochs=100, log_dir='./logs'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision('high')
    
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
        num_workers=4,        # No multiprocessing for in-memory data
        pin_memory=True,
        persistent_workers=False   
        )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test).permute(0,3,1,2).float(),  # Channel-first
                     torch.from_numpy(y_test).float()),
        batch_size=batch_size,
        num_workers=8
    )

    # Define logger and checkpoint callback
    logger = TensorBoardLogger(
        save_dir='logs',
        name='gene_expression',
        version=flavor  # Unique directory per flavor
    )
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(logger.log_dir, "checkpoints"),
        filename=flavor + "-{step}-{val_hard_spearman:.6f}",
        monitor="val_hard_spearman",
        mode="max",
        save_top_k=3
    )

    early_stopping = EarlyStopping(
        monitor='val_hard_spearman',  # Matches your validation metric
        mode='max',                   # Maximize Spearman correlation
        patience=5,                  # Wait 5 epochs with no improvement
        min_delta=0.001,             # Minimum meaningful improvement
        verbose=True,
        divergence_threshold=-0.5,  # Stop if correlation becomes negative
        check_finite=True           # Stop on NaN/inf values
    )
    
    # Define trainer
    trainer = Trainer(
        #precision='16-mixed',
        precision='32-true',
        accelerator='auto',
        enable_model_summary=True,
        benchmark=True, # Enable cudnn benchmarking       
        max_epochs=num_epochs,
        log_every_n_steps=1,
        logger=logger,
        callbacks=[checkpoint_callback, early_stopping],
        devices=1
    )
    checkpoint_dir = os.path.join("logs", "gene_expression", diagnosis, "checkpoints")
    ckpt_path = find_best_checkpoint(checkpoint_dir)  # Implement this
    if ckpt_path:
        print("FOUND BEST CHECKPOINT", ckpt_path)

    if ckpt_path:
        model = Model.load_from_checkpoint(
            ckpt_path,
            gene_covariance=genecov,
            flavor=diagnosis,
            initial_lr = initial_lr,
            n_training_samples=len(X),  # Pass actual training data size
            batch_size=batch_size
        )
        # After loading checkpoint, force gradient computation for SE layers
        for name, param in model.named_parameters():
            if 'se' in name and 'encoder' in name:
                param.requires_grad = True
    else:
        model = Model(genecov, diagnosis, initial_lr, 
                      n_training_samples=len(X),  # Pass actual training data size
                      batch_size=batch_size)

    model.to(device).eval()      
    print(model)

    # Calculate stats BEFORE training starts
    model.data_mean = torch.tensor(X.mean(axis=(0,1,2)), device=device)
    model.data_std = torch.tensor(X.std(axis=(0,1,2)), device=device)
    print("model.data_mean shape", model.data_mean.shape)
    print("model.data_std shape", model.data_std.shape)

    model.train()
        
    trainer.fit(model, train_loader, test_loader)

if __name__ == "__main__":
    from omegaconf import OmegaConf
    from hydra import hydra
    from GeneExpressionAutoencoder import GeneExpressionAutoencoder
    config = OmegaConf.load('resources/config.yaml')
    diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance = hydra(config)
    batch_size = 436 # 346 # 256# 128 # 440
    num_epochs = 1000
    initial_lr=3e-5
    for diagnosis in diagnoses[0:1]:
        mask = diagnosis_mask[diagnosis]
        X, y, genecov = X_train_diagnosis[diagnosis], y_train_diagnosis[diagnosis], gene_covariance[diagnosis]
        fit(GeneExpressionAutoencoder, X, y, genecov, diagnosis, initial_lr,
            batch_size=batch_size,
            num_epochs=num_epochs)