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

warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`")

class GeneExpressionAutoencoder(pl.LightningModule):
    def __init__(self, gene_covariance, flavor, initial_lr, 
                 decoder_input_dim=384,  
                 decoder_output_dim=460,
                 n_training_samples=36000, 
                 batch_size=615,
                 channel_config=[128, 256, 384, 512],  # Adjusted channel config
                 use_checkpoint=True                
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
        self.use_checkpoint = True  # Toggle for memory/speed tradeoff
        self.automatic_optimization = False  # Disable auto-optimization
        self.reg_scheduler = None  # Will be initialized in on_fit_start

    def _init_decoder_weights(self, module):
        # Kaiming init for all linear/conv layers
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            if module.weight.requires_grad:
                nn.init.kaiming_normal_(
                    module.weight, 
                    mode='fan_out',  # For decoder
                    nonlinearity='leaky_relu',
                    a=0.2
                )
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)
    
    # Add encoder initialization
    def _init_encoder_weights(self, module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(
                module.weight,
                mode='fan_in',  # For encoder
                nonlinearity='leaky_relu',
                a=0.2
            )
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)

          
    def forward(self, x):
        return self.decoder(self.encoder(x))

    def spearman_correlation_loss(self, y_pred, y_true):
        # Keep soft spearman for gradients but make it "harder"
        reg_strength = min(self.reg_scheduler.get_strength(), 0.03)  # Tighter cap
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
        # Compute covariance matrix dynamically with gradients
        cov = self.gene_cov_orig.clone()
        cov = 0.5 * (cov + cov.T) + 1e-3 * torch.eye(cov.size(0), device=cov.device)
        L, Q = torch.linalg.eigh(cov)

        min_val = torch.clamp(self.min_eigen, 0.1, 0.9)  # Differentiable clamp
        max_val = torch.clamp(self.max_eigen, 2.0, 5.0)
        L_clamped = torch.clamp(L, min=min_val, max=max_val)  # Now tracks gradients

        gene_cov = Q @ torch.diag(L_clamped) @ Q.T  # Now part of computation graph
    
        residuals = (y_pred - y_true) / (y_true.std() + 1e-8)
        penalty = (residuals @ gene_cov) * residuals
        self.bio_penalty = penalty.mean().clamp(-1.0, 1.0).detach() + penalty.detach().mean()
        self.log("bio/penalty", self.bio_penalty.item(), on_step=False, on_epoch=True)
       
    def pairwise_ranking_loss_calc(self, y_pred, y_true):
        # Pairwise ranking loss
        diff = y_pred.unsqueeze(1) - y_pred.unsqueeze(0)
        target_diff = y_true.unsqueeze(1) - y_true.unsqueeze(0)
        self.rank_loss = torch.mean(torch.clamp(-diff*target_diff, min=0))      
        self.log("batch_rank_loss", self.rank_loss.detach().item(),  # [6]
                 on_step=True, on_epoch=False) 
        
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
        self.bio_penalty_calc(y_pred, y_true)
        self.pairwise_ranking_loss_calc(y_pred, y_true)
        self.spearman_loss = self.spearman_correlation_loss(y_pred, y_true)
    
        # Dynamic weight scheduling based on epoch progress
        progress = self.current_epoch / self.num_epochs
        w_mse = 0.05 * (1 - progress)          # Faster decay
        w_spearman = 1.8 * (0.3 + 0.7*progress) # Earlier focus
        w_bio = 0.05 * (1 - 0.5*progress)      # Reduced constraint
        w_rank = 0.5 * (0.2 + 0.8*progress)  # Progressive emphasis
    
        # Log all weights with appropriate precision
        self.log('loss_weights/mse', w_mse, 
                 on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log('loss_weights/spearman', w_spearman,
                 on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log('loss_weights/bio', torch.tensor(w_bio),
                 on_step=False, on_epoch=True, logger=True)
        self.log('loss_weights/rank', torch.tensor(w_rank),
                 on_step=False, on_epoch=True, logger=True)
    
        return (
            w_mse * self.mse_loss +
            w_bio * self.bio_penalty +
            w_spearman * self.spearman_loss +
            w_rank * self.rank_loss
        )
        
    def normalize(self, x):
        return ((x - self.data_mean.view(1, 3, 1, 1)) / (self.data_std.view(1, 3, 1, 1) + 1e-8)).to(torch.float32)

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
    
        self.manual_backward(loss)

        params = list (self.parameters())
        total_norm = clip_grad_norm_(params, max_norm=5.0)
        self.gradient_check()
        self.log("train/grad_norm",
                 total_norm.item(),
                 prog_bar=True,
                 logger=True)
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
        x, y = batch
        x = self.normalize(x)
        y_pred = self(x)  # Forward pass
        
        # Store predictions/targets for epoch-end metrics
        self.val_preds.append(y_pred.detach().cpu())
        self.val_targets.append(y.detach().cpu())
        
        # Calculate losses (preserve existing logic)
        loss = self.combined_loss(y_pred, y)
        self.val_median_mse.update(self.mse_loss.detach().reshape(1))
        
        # Get current regularization strength
        current_strength = self.reg_scheduler.get_strength()
        
        # Modified Spearman calculations using current regularization strength
        soft_spearman = soft_spearman_validation(
            y_pred, y, 
            regularization_strength=current_strength
        )
        
        hard_spearman = hard_spearman_validation(
            y_pred.cpu().numpy(), 
            y.cpu().numpy()
        )
        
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
                    torch.linalg.eigvalsh(self.gene_cov),
                    global_step=0
                )

    def on_train_epoch_end(self):
        self.log("eigen/min", self.min_eigen, 
                prog_bar=False, logger=True, on_epoch=True)
        self.log("eigen/max", self.max_eigen,
                prog_bar=False, logger=True, on_epoch=True)

        if self.trainer.global_step % 10 == 0:
            self.gradient_check()

        # Add eigenvalue logging here
        if self.logger and (self.current_epoch % 5 == 0):  # Every 5 epochs
            with torch.no_grad():
                L = torch.linalg.eigvalsh(self.gene_cov)
                self.logger.experiment.add_histogram(
                    "eigenvalues/clamped_epoch",
                    L,
                    global_step=self.current_epoch
                )

        # Existing logging
        current_strength = self.reg_scheduler.get_strength()
        self.log("reg_strength", current_strength,
                on_step=False, on_epoch=True, prog_bar=True)
        self.reg_scheduler.step()
        
    def on_fit_start(self):

        self.to(self.device)
        self.decoder._init_weights()  # Now device-aware
        
        # Directly use precomputed stats from setup
        self.data_mean = self.data_mean.to(self.device)
        self.data_std = self.data_std.to(self.device)

        # Initialize validation buffers
        self.num_epochs = self.trainer.max_epochs
        self.val_preds = []
        self.val_targets = []
        self.reg_scheduler = RegularizationScheduler(
            total_epochs=self.num_epochs,
            initial_strength=0.1,  # Reduced initial strength
            final_strength=0.01     # Tighter final regularization
        )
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
        self.logger.log_hyperparams({
            "initial_min_eigen": self.min_eigen.item(),
            "initial_max_eigen": self.max_eigen.item()
        })
        # Get essential parameters from model configuration
        batch_size = self.hparams.get('batch_size', 615)  # Fallback to default
        total_samples = self.hparams.get('n_training_samples', 50000)  # Add this to __init__
    
        # Calculate steps_per_epoch safely
        steps_per_epoch = (total_samples + batch_size - 1) // batch_size
        
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.initial_lr * 5,  # 0.0005
            betas=(0.95, 0.999),  # Smoother momentum
            weight_decay=1e-6  # Reduced regularization
        )
        
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=0.001,  # Higher peak
            epochs=self.trainer.max_epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.4,  # Longer warmup
            div_factor=10,  # Faster warmup
            final_div_factor=1e3
        )

        self.logger.log_hyperparams({
            "initial_lr": self.initial_lr,
            "max_lr": 0.0002  # From your OneCycleLR config
        })
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1
            }
        }


    @torch.no_grad()
    def predict(self, X_batch):
        self.eval()
        X_batch = X_batch.to(self.device).float()
        X_batch = (X_batch - self.data_mean.view(1, 1, 1, 3)) / (self.data_std.view(1, 1, 1, 3) + 1e-8)
        return self(X_batch).cpu().numpy()



    