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
        gene_expression = self.decoder(encoded_features)
        return gene_expression

    def spearman_correlation_loss(self, yhat_batch, y_batch):
        return -soft_spearman_validation(yhat_batch, y_batch, 0.45)
        
    def combined_loss(self, y_pred, y_true):  
        self.mse_loss = self.mse_loss_fn(y_pred, y_true)
        self.spearman_loss = self.spearman_correlation_loss(y_pred, y_true)
        self.spearman_corr = - self.spearman_loss
        alpha = torch.sigmoid((self.mse_loss - 0.1) * 10)  # Smooth transition around MSE=0.1
        return alpha * self.mse_loss + (1-alpha) * self.spearman_loss
        
    def fit(self, X, y, batch_size=128, num_epochs=100, lr=0.001, log_dir='./logs', flavor='all'):
        self.flavor = flavor
        self.batch_size = batch_size
        self.batch_step = 0
        self.process = str(os.getpid())
        self.train()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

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
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        scaler = torch.amp.GradScaler()

        # Training loop
        self.num_epochs = num_epochs
        for epoch in tqdm(range(self.num_epochs), desc="Epochs"):
            self.train()
            train_loss = 0
            train_corr = 0
            train_mse_loss = 0  # Initialize MSE loss tracker
            for X_batch, y_batch in tqdm(train_loader, desc="Batches", leave=False):
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                optimizer.zero_grad()
                
                with torch.amp.autocast('cuda'):
                    y_pred = self(X_batch)
                    loss = self.combined_loss(y_pred, y_batch)
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
                train_loss += loss.item()
                train_corr += self.spearman_corr
                train_mse_loss += self.mse_loss.item()  # Accumulate MSE loss
    
            train_loss /= len(train_loader)
            train_corr /= len(train_loader)
            train_mse_loss /= len(train_loader)  # Average MSE loss over batches
    
            # Evaluate on test set
            self.eval()
            test_loss = 0
            test_corr = 0
            test_mse_loss = 0  # Initialize test MSE loss tracker
            with torch.no_grad():
                for X_batch, y_batch in tqdm(test_loader, desc="Test Batches", leave=False):
                    X_batch = X_batch.to(self.device)
                    y_batch = y_batch.to(self.device)
                    y_pred = self(X_batch)
                    loss = self.combined_loss(y_pred, y_batch)
                    self.mse_loss = self.mse_loss_fn(y_pred, y_batch)  # Calculate MSE loss for this test batch
                    test_loss += loss.item()
                    test_corr += self.spearman_corr
                    test_mse_loss += self.mse_loss.item()  # Accumulate test MSE loss
    
            test_loss /= len(test_loader)
            test_corr /= len(test_loader)
            test_mse_loss /= len(test_loader)  # Average test MSE loss over batches
    
            print(f"Epoch [{epoch+1}/{self.num_epochs}]")
            print(f"Train Loss: {train_loss:.6f}, Train Spearman: {train_corr:.6f}, Train MSE Loss: {train_mse_loss:.6f}")
            print(f"Test Loss: {test_loss:.6f}, Test Spearman: {test_corr:.6f}, Test MSE Loss: {test_mse_loss:.6f}")
            self.save_weights('resources', epoch+1, self.flavor, test_corr)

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
            with torch.amp.autocast('cuda'):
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
