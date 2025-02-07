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
from differentiable_spearmanr import differentiable_spearmanr
from REXScheduler import REXScheduler
from CustomEncoder import CustomEncoder
from ResNetDecoder import ResNetDecoder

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
        gene_expression = self.decoder(encoded_features)
        return gene_expression

    def spearman_correlation_loss(self, yhat_batch, y_batch):
        return -differentiable_spearmanr(yhat_batch, y_batch, 0.1).mean()
        
    def combined_loss(self, y_pred, y_true):  
        self.mse_loss = self.mse_loss_fn(y_pred, y_true)
        self.spearman_loss = self.spearman_correlation_loss(y_pred, y_true)
        self.spearman_corr = - self.spearman_loss
        alpha = 0.5 if self.mse_loss > 0.1 else 0.05
        return alpha * self.mse_loss + (1-alpha) * self.spearman_loss
        
    def fit_batch(self, X_batch, y_batch, batch_idx, optimizer, scaler):
        self.batch_step += 1
        optimizer.zero_grad()
        
        with torch.amp.autocast('cuda'):
            yhat_batch = self(X_batch)
            loss = self.combined_loss(yhat_batch, y_batch)
        
        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        
        loss_value = loss.item()
        del loss, yhat_batch
        gc.collect()
        torch.cuda.empty_cache()
        return loss_value

    def fit_epoch(self, train_loader, epoch, optimizer, scaler, scheduler):
        self.train()
        self.epoch = epoch
        total_loss = 0
        total_corr = 0
        for batch_idx, (X_batch, y_batch) in enumerate(tqdm(train_loader, desc="Batches", leave=False)):
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            loss = self.fit_batch(X_batch, y_batch, batch_idx, optimizer, scaler)
            total_loss += loss
            total_corr += self.spearman_corr
            Batch = epoch * len(train_loader) + batch_idx
   
        avg_loss = total_loss / len(train_loader)
        avg_corr = total_corr / len(train_loader)
        scheduler.step()

        print(f"Epoch [{epoch+1}/{self.num_epochs}], Spearman: {avg_corr:.6f} Loss: {avg_loss:.6f}")
        self.save_weights('resources', epoch+1, self.flavor, avg_corr)
        return avg_loss

    def fit(self, X, y, batch_size=128, num_epochs=100, lr=0.001, log_dir='./logs', flavor='all'):
        self.flavor = flavor
        self.batch_size = batch_size
        self.batch_step = 0
        self.process = str(os.getpid())
        self.train()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
   
        optimizer = optim.Adam(self.parameters(), lr=lr)
        scaler = torch.amp.GradScaler('cuda')  # For mixed precision training
        
        # Define AutoAugment and normalization transformation
        autoaugment_transform = transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10)
        transform_pipeline = transforms.Compose([
            lambda x: (x * 255).to(torch.uint8),  # Convert to uint8
            autoaugment_transform,
            lambda x: x.to(torch.float32) / 255.0,  # Convert back to float32 and normalize
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize
        ])
        
        train_dataset = CustomDataset(X, y, transform=transform_pipeline)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        
        # REX Scheduler
        total_steps = num_epochs * len(train_loader)
        scheduler = REXScheduler(optimizer, initial_lr=lr, final_lr=lr*0.01, total_steps=total_steps)
        
        self.num_epochs = num_epochs      
        for epoch in tqdm(range(self.num_epochs), desc="Epochs"):
            avg_loss = self.fit_epoch(train_loader, epoch, optimizer, scaler, scheduler)

    def predict(self, X_batch):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.eval()
        self.to(self.device)
        with torch.no_grad():
            # Ensure X_batch has the correct shape (B, C, H, W)
            if X_batch.dim() == 4 and X_batch.shape[1] != 3:
                X_batch = X_batch.permute(0, 3, 1, 2)
            elif X_batch.dim() == 3:
                X_batch = X_batch.unsqueeze(1)
            
            # Apply normalization for prediction
            normalize_transform = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            X_batch = normalize_transform(X_batch)
            
            X_batch = X_batch.to(self.device).float()
            yhat_batch = self(X_batch)
        return yhat_batch.to('cpu').numpy()

    def save_weights(self, save_dir, epoch, flavor, loss):
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # Move model to CPU before saving
        self.cpu()
        tag = f'{flavor}_{loss:0.6f}'
        torch.save(self.state_dict(), os.path.join(save_dir, f'autoencoder_model_{tag}.pt'))
        torch.save(self.encoder.state_dict(), os.path.join(save_dir, f'encoder_{tag}.pt'))
        torch.save(self.decoder.state_dict(), os.path.join(save_dir, f'decoder_{tag}.pt'))
        
        # Move model back to GPU if needed
        self.to(self.device)
        
        print(f"[{epoch+1}] Model weights saved in {save_dir} for {tag}")
    
    def load_weights(self, load_dir, epoch=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        extension = f'_{epoch}' if epoch else ''
        gan_fn, enc_fn, dec_fn = f'autoencoder_model{extension}.pt', f'encoder{extension}.pt', f'decoder{extension}.pt'
        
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
