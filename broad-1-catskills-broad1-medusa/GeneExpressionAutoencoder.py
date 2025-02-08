import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import numpy as np
from torchvision import transforms
import torchvision.transforms.functional as TF
import torch.nn.functional as F
import os, math, gc
from soft_spearman_validation import soft_spearman_validation
from hard_spearman_validation import hard_spearman_validation
from REXScheduler import REXScheduler
from CustomEncoder import CustomEncoder
from ResNetDecoder import ResNetDecoder
from sklearn.model_selection import train_test_split

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, transform):
        # Convert NumPy arrays to PyTorch tensors and permute X
        self.X = torch.from_numpy(X).permute(0, 3, 1, 2).float()
        self.y = torch.from_numpy(y).float()
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        if self.transform:
            x = self.transform(x)
        return x, y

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
        # Convert scalar operations to tensor math
        decay_rate = torch.tensor(-0.05, device=self.device)
        current_epoch_tensor = torch.tensor(self.current_epoch, 
                                          dtype=torch.float32,
                                          device=self.device)
        strength = 0.6 * torch.exp(decay_rate * current_epoch_tensor)
        return -soft_spearman_validation(yhat_batch, y_batch, strength)

    def combined_loss(self, y_pred, y_true):
        self.mse_loss = self.mse_loss_fn(y_pred, y_true)
        if torch.isinf(self.mse_loss).any():
            print(f"Inf in MSE loss at epoch {self.current_epoch}")
    
        self.spearman_loss = self.spearman_correlation_loss(y_pred, y_true)
        if torch.isnan(self.spearman_loss).any():
            print(f"NaN in spearman loss at epoch {self.current_epoch}")
    
        self.spearman_corr = -self.spearman_loss
        
        # Stabilized biological penalty
        residuals = y_pred - y_true
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            penalty_term = residuals @ self.gene_cov
        biological_penalty = torch.sum(penalty_term * residuals) / penalty_term.numel()  # Normalized
        bio_weight = 0.005  # Reduced weight
        alpha_val = 1 - (self.current_epoch/self.num_epochs)**2
        alpha = torch.clamp(torch.tensor(alpha_val, device=self.device), 0.2, 0.8)
        
        l2_penalty = 1e-4 * sum(p.norm(2) for p in self.parameters())
        
        return (alpha * self.mse_loss + 
                (1 - alpha) * self.spearman_loss + 
                bio_weight * biological_penalty +
                l2_penalty)

    def fit(self, X, y, gene_covariance, batch_size=128, num_epochs=100, lr=0.001, log_dir='./logs', flavor='all'):
        self.flavor = flavor
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.current_epoch = 0

        # Device setup
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        # Convert gene_covariance to PyTorch tensor and move to device
        self.gene_cov = torch.tensor(gene_covariance, dtype=torch.float32, device=self.device)

        # Split data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

        # Convert data to PyTorch tensors and create DataLoaders
        X_train_tensor = torch.from_numpy(X_train).permute(0, 3, 1, 2).float()
        y_train_tensor = torch.from_numpy(y_train).float()
        X_test_tensor = torch.from_numpy(X_test).permute(0, 3, 1, 2).float()
        y_test_tensor = torch.from_numpy(y_test).float()

        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        # Define optimizer and scaler
        optimizer = torch.optim.AdamW(self.parameters(), lr=3e-4, weight_decay=1e-4)  # Higher initial LR
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, 
            max_lr=5e-4,  # Peak learning rate
            total_steps=num_epochs * len(train_loader),
            pct_start=0.3)        
        scaler = torch.amp.GradScaler()

        # Training loop
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            self.train()
            train_loss = 0
            train_corr = 0
            train_mse_loss = 0
            grad_norms = []
            
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                optimizer.zero_grad()
                
                with torch.amp.autocast('cuda'):
                    y_pred = self(X_batch)
                    loss = self.combined_loss(y_pred, y_batch)
                
                scaler.scale(loss).backward()
                
                # Gradient sanity checks
                scaler.unscale_(optimizer)
                for name, param in self.named_parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any():
                            print(f"NaN in {name} grad")
                            param.grad[torch.isnan(param.grad)] = 0
                        if torch.isinf(param.grad).any():
                            print(f"Inf in {name} grad")
                            param.grad[torch.isinf(param.grad)] = 0
                            
                # Conservative gradient clipping
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.parameters(),
                    max_norm=min(1.0, 0.5 + epoch*0.05),  # Tighter bounds
                    error_if_nonfinite=False
                )
                grad_norms.append(grad_norm.item())
                
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                
                train_loss += loss.item()
                train_corr += self.spearman_corr
                train_mse_loss += self.mse_loss.item()
        
                train_loss /= len(train_loader)
                train_corr /= len(train_loader)
                train_mse_loss /= len(train_loader)
                
            avg_grad_norm = np.mean(grad_norms)

            # Validation phase
            self.eval()
            test_loss = 0
            test_corr = 0
            test_mse_loss = 0
            all_preds = []
            all_targets = []
            
            with torch.no_grad():
                for X_batch, y_batch in test_loader:
                    X_batch = X_batch.to(self.device)
                    y_batch = y_batch.to(self.device)
                    y_pred = self(X_batch)
                    loss = self.combined_loss(y_pred, y_batch)
                    self.mse_loss = self.mse_loss_fn(y_pred, y_batch)
                    test_loss += loss.item()
                    test_corr += self.spearman_corr.item()
                    test_mse_loss += self.mse_loss.item()
                    
                    all_preds.append(y_pred.cpu())
                    all_targets.append(y_batch.cpu())

            test_loss /= len(test_loader)
            test_corr /= len(test_loader)
            test_mse_loss /= len(test_loader)
            
            # Hard Spearman validation
            hard_spearman = hard_spearman_validation(
                torch.cat(all_preds).numpy(),
                torch.cat(all_targets).numpy()
            )

            # Reporting
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print(f"Train Loss: {train_loss:.4f} | MSE: {train_mse_loss:.4f} | Spearman: {train_corr:.4f}")
            print(f"Test Loss: {test_loss:.4f} | MSE: {test_mse_loss:.4f} | Soft Spearman: {test_corr:.4f}")
            print(f"Hard Spearman: {hard_spearman:.4f} | Grad Norm: {avg_grad_norm:.4f}")
            print(f"Current LR: {scheduler.get_last_lr()[0]:.2e}")  # Add to batch loop
            
            # Save checkpoint
            self.save_weights('resources', epoch+1, flavor, hard_spearman)

    def predict(self, X_batch):
        self.eval()
        with torch.no_grad():
            # Input normalization and formatting
            if X_batch.dim() == 4 and X_batch.shape[1] != 3:
                X_batch = X_batch.permute(0, 3, 1, 2)
            elif X_batch.dim() == 3:
                X_batch = X_batch.unsqueeze(1)
            
            normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                            std=[0.229, 0.224, 0.225])
            X_batch = normalize(X_batch.to(self.device).float())
            
            with torch.amp.autocast(device_type='cuda', enabled=torch.cuda.is_available()):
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
