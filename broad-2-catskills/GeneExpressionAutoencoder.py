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
            self.log("metrics/soft_spearman/train_batch",
                 self.spearman_rho,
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
        #self.log("eigen/raw_min", L.min())
        #self.log("eigen/raw_max", L.max())
        #self.log("eigen/clamped_min", L_clamped.min())
        #self.log("eigen/clamped_max", L_clamped.max())

    def pairwise_ranking_loss_calc(self, y_pred, y_true):
        # Convert to normalized probabilities
        pred_probs = torch.softmax(y_pred, dim=1)
        target_probs = torch.softmax(y_true, dim=1)
        
        # ListNet-style top-1 approximation with temperature
        temperature = 0.7
        pred_top = torch.log_softmax(y_pred/temperature, dim=1)
        target_top = torch.softmax(y_true/temperature, dim=1)
        
        self.rank_loss = F.kl_div(pred_top, target_top, reduction='batchmean')
        #self.log("batch_rank_loss", self.rank_loss.detach().item())
        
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
        
        #avg_corr_coef = torch.mean(torch.stack(correlations))
        #self.log("metrics/avg_corr_coef", avg_corr_coef)
        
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
        x, y = batch
        x = self.normalize(x)
        opt = self.optimizers()
        opt.zero_grad()
        y_pred = self(x)
        loss = self.combined_loss(y_pred, y)
        
        # Backward pass with manual gradient computation
        self.manual_backward(loss)
        
        # Increase max_norm to 5.0 to allow larger gradients
        total_norm = torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=5.0)
        
        opt.step()
        
        # Logging learning rate and training MSE
        current_lr = opt.param_groups[0]['lr']
        self.log("learning_rate_log10", torch.log10(torch.tensor(current_lr, device=self.device)),
                 on_step=True, on_epoch=False, prog_bar=True, logger=True, sync_dist=True)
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
        self.log("val/loss_components/mse_median", median_mse, logger=True, sync_dist=True, rank_zero_only=True)
        self.val_median_mse.reset()
        
        # Existing spearman calculation
        spearman = hard_spearman_validation(all_preds.cpu().numpy(), 
                                          all_targets.cpu().numpy())
        self.log("val_hard_spearman", spearman, logger=True, sync_dist=True)
        self.unfreeze_BN_stats()
        
    @rank_zero_only  # Only log on main process
    def on_train_start(self):
        """Initialize logger-dependent operations after trainer setup"""
        super().on_train_start()
        
        # Log initial eigenvalue distribution
        if False and self.logger:  # Safety check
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
        #self.log("eigen/min", self.min_eigen, prog_bar=False, logger=True, on_epoch=True)
        #self.log("eigen/max", self.max_eigen,prog_bar=False, logger=True, on_epoch=True)

        if self.trainer.global_step % 10 == 0:
            self.gradient_check()

        # Existing logging
        current_strength = self.reg_scheduler.get_strength()
        #self.log("reg_strength", current_strength, on_step=False, on_epoch=True, prog_bar=True)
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

        if False and self.logger:  # Safety check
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



    