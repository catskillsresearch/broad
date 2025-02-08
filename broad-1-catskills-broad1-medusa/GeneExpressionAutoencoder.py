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
from CustomEncoder import CustomEncoder
from ResNetDecoder import ResNetDecoder
from sklearn.model_selection import train_test_split

class GeneExpressionAutoencoder(nn.Module):
    def __init__(self, decoder_input_dim=320, decoder_output_dim=460):
        super(GeneExpressionAutoencoder, self).__init__()
        self.encoder = CustomEncoder(output_dim=decoder_input_dim)
        self.decoder = ResNetDecoder(input_dim=decoder_input_dim, output_dim=decoder_output_dim)
        self.mse_loss_fn = nn.MSELoss()
        
    def forward(self, x):
        encoded_features = self.encoder(x)
        return self.decoder(encoded_features)

    def spearman_correlation_loss(self, yhat_batch, y_batch):
        return -soft_spearman_validation(yhat_batch, y_batch, regularization_strength=0.9)

    def combined_loss(self, y_pred, y_true):
        residuals = y_pred - y_true
        if torch.isnan(residuals).any():
            raise ValueError("NaN in residuals")

        # Numerical stability improvements
        self.mse_loss = self.mse_loss_fn(y_pred, y_true)
        self.spearman_loss = self.spearman_correlation_loss(y_pred, y_true)
        self.spearman_corr = -self.spearman_loss
        
        # Stabilized alpha decay
        alpha_val = 1 - (self.current_epoch/self.num_epochs)
        alpha = torch.clamp(torch.tensor(alpha_val, device=self.device), 0.2, 0.5)
        
        # Regularized biological penalty
        residuals = y_pred - y_true
        #with torch.amp.autocast('cuda'):
        if 1:
            penalty_term = residuals @ self.gene_cov
            penalty_term = torch.nan_to_num(penalty_term)  # Sanitize
            biological_penalty = torch.sum(
                    (penalty_term * residuals).clip(-1e4, 1e4)  # Prevent magnitude explosion
                ) / (residuals.shape[0] + 1e-8)
    
        print(f"MSE: {self.mse_loss.item()}, Spearman: {-self.spearman_loss.item()}, BioPenalty: {biological_penalty.item()}")
        
        # Reduce biological penalty weight
        penalty_input = biological_penalty / self.gene_cov.size(0)  # Batch-normalize
        penalty_weight = torch.sigmoid(penalty_input / 1e6)  # More conservative scaling    
        return (0.4 * alpha * self.mse_loss +
                0.6 * (1 - alpha) * self.spearman_loss +
                0.005 * penalty_weight * biological_penalty)

    def fit(self, X, y, gene_covariance, batch_size=128, num_epochs=100, log_dir='./logs', flavor='all'):
        assert not np.isnan(X).any(), "NaN values in input features"
        assert not np.isnan(y).any(), "NaN values in target values"
        assert not np.isnan(gene_covariance).any(), "NaN values in gene covariance matrix"
        torch.autograd.set_detect_anomaly(True)
        cond_number = np.linalg.cond(gene_covariance)
        assert cond_number < 1e6, f"Ill-conditioned covariance matrix (cond={cond_number:.1e})"
        
        self.flavor = flavor
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.current_epoch = 0

        # Device setup
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        # Covariance matrix regularization
        assert not np.isnan(gene_covariance).any(), "Input covariance contains NaNs"
        # Enhanced regularization (increase from 1e-4 to 1e-3)
        self.gene_cov = torch.tensor(gene_covariance, dtype=torch.float32, device=self.device)
        self.gene_cov += 1e-2 * torch.eye(self.gene_cov.size(0), device=self.device)  # Increased from 1e-6
        L, Q = torch.linalg.eigh(self.gene_cov)
        L_clipped = torch.clamp(L, min=1e-4, max=1e4)  # Prevent extreme eigenvalues
        self.gene_cov = Q @ torch.diag(L_clipped) @ Q.T
        self.gene_cov = torch.nan_to_num(self.gene_cov)  # Explicit NaN removal
        
        # Data splitting and preparation
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
        
        train_dataset = TensorDataset(
            torch.from_numpy(X_train).permute(0, 3, 1, 2).float(),
            torch.from_numpy(y_train).float()
        )
        test_dataset = TensorDataset(
            torch.from_numpy(X_test).permute(0, 3, 1, 2).float(),
            torch.from_numpy(y_test).float()
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        # Optimizer configuration
        optimizer = torch.optim.AdamW(self.parameters(), lr=0.00098, weight_decay=1e-3)  # 20x reduction
        scheduler = torch.optim.lr_scheduler.LinearLR(
                            optimizer, start_factor=0.01, total_iters=100
                        )
        scaler = torch.amp.GradScaler('cuda')
        # Training loop
        normalize = transforms.Normalize(mean=X.mean(), std=X.std())
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            self.train()
            train_loss = 0.0
            train_corr = 0.0
            train_mse_loss = 0.0
            grad_norms = []

            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                assert not torch.isnan(X_batch).any(), "NaN in input batch pre-norm"
                assert not torch.isnan(y_batch).any(), "NaN in target batch pre-norm"
                
                X_batch = normalize(X_batch) 

                assert not torch.isnan(X_batch).any(), "NaN in input batch post-norm"
                assert not torch.isnan(y_batch).any(), "NaN in target batch post-norm"
               
                optimizer.zero_grad()

                #with torch.amp.autocast('cuda'):
                if 1:
                    y_pred = self(X_batch)
                    loss = self.combined_loss(y_pred, y_batch)

                scaler.scale(loss).backward()
                
                # Gradient sanitization
                scaler.unscale_(optimizer)
                for name, param in self.named_parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                            print(f"Resetting {name} gradients")
                            param.grad = torch.zeros_like(param.grad)

                # Gradient clipping
                for param in self.parameters():
                    if param.grad is not None:
                        param.grad = param.grad - param.grad.mean()  # Reduce extreme values
                grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=0.05)
                print(f"Grad norm: {grad_norm}")  # Log to detect issues
                grad_norms.append(grad_norm.item())

                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                train_loss += loss.item()
                train_corr += self.spearman_corr.item()
                train_mse_loss += self.mse_loss.item()

            # Loss normalization
            train_loss /= len(train_loader)
            train_corr /= len(train_loader)
            train_mse_loss /= len(train_loader)
            avg_grad_norm = np.mean(grad_norms)

            # Validation phase
            self.eval()
            test_loss = 0.0
            test_corr = 0.0
            test_mse_loss = 0.0
            all_preds = []
            all_targets = []

            with torch.no_grad():
                for X_batch, y_batch in test_loader:
                    X_batch = X_batch.to(self.device)
                    y_batch = y_batch.to(self.device)
                    
                    y_pred = self(X_batch)
                    loss = self.combined_loss(y_pred, y_batch)
                    
                    test_loss += loss.item()
                    test_corr += self.spearman_corr.item()
                    test_mse_loss += self.mse_loss.item()
                    
                    all_preds.append(y_pred.cpu())
                    all_targets.append(y_batch.cpu())

            test_loss /= len(test_loader)
            test_corr /= len(test_loader)
            test_mse_loss /= len(test_loader)
            
            # Hard correlation validation
            hard_spearman = hard_spearman_validation(
                torch.cat(all_preds).numpy(),
                torch.cat(all_targets).numpy()
            )

            # Training metrics
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print(f"Train Loss: {train_loss:.4f} | MSE: {train_mse_loss:.4f} | Spearman: {train_corr:.4f}")
            print(f"Test Loss: {test_loss:.4f} | MSE: {test_mse_loss:.4f} | Soft Spearman: {test_corr:.4f}")
            print(f"Hard Spearman: {hard_spearman:.4f} | Grad Norm: {avg_grad_norm:.4f}")
            print(f"Current LR: {scheduler.get_last_lr()[0]:.2e}")

            # Model checkpointing
            self.save_weights(log_dir, epoch+1, flavor, hard_spearman)

    def predict(self, X_batch):
        self.eval()
        with torch.no_grad():
            # Input normalization
            if X_batch.dim() == 4 and X_batch.shape[1] != 3:
                X_batch = X_batch.permute(0, 3, 1, 2)
            elif X_batch.dim() == 3:
                X_batch = X_batch.unsqueeze(1)

            normalize = transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
            X_batch = normalize(X_batch.to(self.device).float())

            #with torch.amp.autocast('cuda'):
            if 1:
                return self(X_batch).cpu().numpy()

    def save_weights(self, save_dir, epoch, flavor, loss):
        os.makedirs(save_dir, exist_ok=True)
        tag = f'{flavor}_{loss:.6f}'
        
        # Save full model and components
        torch.save(self.state_dict(), os.path.join(save_dir, f'model_{tag}.pt'))
        torch.save(self.encoder.state_dict(), os.path.join(save_dir, f'encoder_{tag}.pt'))
        torch.save(self.decoder.state_dict(), os.path.join(save_dir, f'decoder_{tag}.pt'))
        
        print(f"Saved model checkpoint: {tag}")
    
    def load_weights(self, load_dir, epoch=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        extension = f'_{epoch}' if epoch else ''
        gan_fn, enc_fn, dec_fn = f'model{extension}.pt', f'encoder{extension}.pt', f'decoder{extension}.pt'
        
        # Load weights to CPU first
        self.load_state_dict(torch.load(os.path.join(load_dir, gan_fn), map_location='cpu'))
        print("load", gan_fn)
        self.encoder.load_state_dict(torch.load(os.path.join(load_dir, enc_fn), map_location='cpu'))
        print("load", enc_fn)
        self.decoder.load_state_dict(torch.load(os.path.join(load_dir, dec_fn), map_location='cpu'))
        print("load", dec_fn)
        
        # Move model to appropriate device
        self.to(self.device)
        
        print(f"Model weights loaded from {load_dir}")

    @classmethod
    def load_for_prediction(cls, load_dir, epoch=None, **kwargs):
        model = cls(**kwargs)
        model.load_weights(load_dir, epoch)
        return model