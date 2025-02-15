import torch, warnings
import pytorch_lightning as pl
from CustomEncoder import CustomEncoder
from ResNetDecoder import ResNetDecoder
from torch import nn
from fit import fit
from soft_spearman_validation import soft_spearman_validation
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from RegularizationScheduler import RegularizationScheduler
from hard_spearman_validation import hard_spearman_validation
from torch.nn.utils import clip_grad_norm_

warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`")

class GeneExpressionAutoencoder(pl.LightningModule):

    def __init__(self, gene_covariance, flavor, initial_lr, 
                 decoder_input_dim=256, decoder_output_dim=460,
                 n_training_samples=36000, batch_size=615):  # Add these
        super().__init__()
        self.save_hyperparameters()  
        self.initial_lr = initial_lr
        self.flavor = flavor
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
        self.reg_scheduler = None  # Will be initialized in on_fit_start
        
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
        reg_strength = self.reg_scheduler.get_strength()
        self.spearman_rho = soft_spearman_validation(y_pred, y_true, reg_strength).mean()
        # Log raw correlation value before negation
        self.log("batch_spearman_rho", self.spearman_rho.detach().item(),  # [1] Detach and convert to float
                 on_step=True, on_epoch=False, prog_bar=False)  # [2] Batch-level only
        return -self.spearman_rho

    def bio_penalty_calc(self, y_pred, y_true):
        # Biological penalty with gradient stabilization
        residuals = (y_pred - y_true) / (y_true.std() + 1e-8)
        penalty = (residuals @ self.gene_cov) * residuals
        self.bio_penalty = penalty.mean().clamp(-1.0, 1.0).detach() + penalty.detach().mean()
        self.log("batch_bio_penalty", self.bio_penalty.item(),  # [4] Already detached
                 on_step=True, on_epoch=False)
        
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
        self.log("batch_mse", self.mse_loss.detach().item(),  # [3]
                 on_step=True, on_epoch=False)
   
    def combined_loss(self, y_pred, y_true):
        self.mse_loss_calc(y_pred, y_true)
        self.bio_penalty_calc(y_pred, y_true)
        self.pairwise_ranking_loss_calc(y_pred, y_true)
        self.spearman_loss = self.spearman_correlation_loss(y_pred, y_true)
    
        # Dynamic weight scheduling based on epoch progress
        progress = self.current_epoch / self.num_epochs
        w_mse = 0.2 * (1 - torch.sqrt(torch.tensor(progress)))  # Decaying MSE weight
        w_spearman = 0.5 * (1 + progress)                       # Increasing Spearman focus
        w_bio = 0.1                                            # Biological constraint weight
        w_rank = 0.2                                           # Ranking preservation weight
    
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

    def training_step(self, batch, batch_idx):
        x, y = batch
        x = self.normalize(x)
    
        opt = self.optimizers()
        opt.zero_grad()
    
        y_pred = self(x)
        loss = self.combined_loss(y_pred, y)
    
        self.manual_backward(loss)

        params = (p for p in self.parameters() if p.requires_grad)
        total_norm = clip_grad_norm_(
            parameters=params,  # Critical filter [2][4]
            max_norm=1.5,
            norm_type=2.0,
            error_if_nonfinite=True
        )
        self.log("grad_norm", total_norm.item(), prog_bar=True)  # Item() converts to float [1][3]

        opt.step()
    
        self.log("train_mse", self.mse_loss.detach().item())
    
        return loss.detach()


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
        all_preds = torch.cat(self.val_preds)
        all_targets = torch.cat(self.val_targets)
        spearman = hard_spearman_validation(all_preds.cpu().numpy(), 
                                            all_targets.cpu().numpy())
        self.log("val_hard_spearman", spearman)
        del all_preds, all_targets
        torch.cuda.empty_cache()

    def on_train_epoch_start(self):
        self.eval()  # Enter evaluation mode for covariance update
        with torch.no_grad():
            self.update_covariance()
        self.train()

    def on_train_epoch_end(self):
        # Log current regularization strength before updating
        current_strength = self.reg_scheduler.get_strength()
        self.log("reg_strength", current_strength, 
                 on_step=False, on_epoch=True, prog_bar=True)
        # Update scheduler for next epoch
        self.reg_scheduler.step()
        
    def on_fit_start(self):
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

    def configure_optimizers(self):
        # Get essential parameters from model configuration
        batch_size = self.hparams.get('batch_size', 615)  # Fallback to default
        total_samples = self.hparams.get('n_training_samples', 50000)  # Add this to __init__
    
        # Calculate steps_per_epoch safely
        steps_per_epoch = (total_samples + batch_size - 1) // batch_size
        
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.initial_lr * 2,  # 0.0001 as intended
            betas=(0.9, 0.999),
            weight_decay=1e-5
        )
        
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=0.0002,
            epochs=self.trainer.max_epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.3,
            div_factor=25,  # Helps with low initial LR
            final_div_factor=1e4
        )
        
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



    