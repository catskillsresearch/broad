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
from sklearn.decomposition import PCA
from scipy.stats import pearsonr
from differentiable_spearmanr import differentiable_spearmanr
from torch.cuda.amp import autocast, GradScaler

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

class REXScheduler:
    def __init__(self, optimizer, initial_lr, final_lr, total_steps):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.final_lr = final_lr
        self.total_steps = total_steps
        self.current_step = 0

    def step(self):
        self.current_step += 1
        progress = self.current_step / self.total_steps
        lr = self.initial_lr * (self.final_lr / self.initial_lr) ** progress
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def get_last_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]

class CustomEncoder(nn.Module):
    def __init__(self, output_dim=320):
        super(CustomEncoder, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU6(inplace=True)
        
        self.inverted_residual_1 = self._make_layer(32, 16, 1, 1)
        self.inverted_residual_2 = self._make_layer(16, 24, 2, 2)
        self.inverted_residual_3 = self._make_layer(24, 32, 3, 2)
        self.inverted_residual_4 = self._make_layer(32, 64, 4, 2)
        self.inverted_residual_5 = self._make_layer(64, 96, 3, 1)
        self.inverted_residual_6 = self._make_layer(96, 160, 3, 2)
        self.inverted_residual_7 = self._make_layer(160, 320, 1, 1)
        
        self.conv_last = nn.Conv2d(320, output_dim, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn_last = nn.BatchNorm2d(output_dim)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
    def _make_layer(self, inp, oup, num_blocks, stride):
        layers = []
        layers.append(InvertedResidual(inp, oup, stride, expand_ratio=6))
        for i in range(1, num_blocks):
            layers.append(InvertedResidual(oup, oup, 1, expand_ratio=6))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        
        x = self.inverted_residual_1(x)
        x = self.inverted_residual_2(x)
        x = self.inverted_residual_3(x)
        x = self.inverted_residual_4(x)
        x = self.inverted_residual_5(x)
        x = self.inverted_residual_6(x)
        x = self.inverted_residual_7(x)
        
        x = self.relu(self.bn_last(self.conv_last(x)))
        x = self.avgpool(x)
        return x.view(x.size(0), -1)

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        layers = []
        if expand_ratio != 1:
            layers.append(nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
            
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNetDecoder(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_rate=0.3):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, 512)
        self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.layer1 = self._make_layer(64, 64, 3)
        self.layer2 = self._make_layer(64, 128, 3, stride=2)
        self.layer3 = self._make_layer(128, 256, 3, stride=2)
        self.layer4 = self._make_layer(256, 512, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(512, 256)
        self.fc2 = nn.Linear(256, output_dim)
        self.dropout = nn.Dropout(dropout_rate)

    def _make_layer(self, in_channels, out_channels, num_blocks, stride=1):
        layers = []
        layers.append(ResidualBlock1D(in_channels, out_channels, stride))
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock1D(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.input_proj(x)
        x = x.unsqueeze(1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class GeneExpressionAutoencoder(nn.Module):
    def __init__(self, decoder_input_dim=320, decoder_output_dim=460):
        super(GeneExpressionAutoencoder, self).__init__()
        self.encoder = CustomEncoder(output_dim=decoder_input_dim)
        self.decoder = ResNetDecoder(input_dim=decoder_input_dim, output_dim=decoder_output_dim)
        self.mse_loss_fn = nn.MSELoss()
        self.scaler = GradScaler()
        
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
        
    def fit_batch(self, X_batch, y_batch, batch_idx):
        self.batch_step += 1
        self.optimizer.zero_grad()
        
        with autocast():
            yhat_batch = self(X_batch)
            loss = self.combined_loss(yhat_batch, y_batch)
        
        self.scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        
        loss_value = loss.item()
        del loss, yhat_batch
        gc.collect()
        torch.cuda.empty_cache()
        return loss_value

    def fit_epoch(self, train_loader, epoch):
        self.train()
        self.epoch = epoch
        total_loss = 0
        total_corr = 0
        for batch_idx, (X_batch, y_batch) in enumerate(tqdm(train_loader, desc="Batches", leave=False)):
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            loss = self.fit_batch(X_batch, y_batch, batch_idx)
            total_loss += loss
            total_corr += self.spearman_corr
            Batch = epoch * len(train_loader) + batch_idx
   
        avg_loss = total_loss / len(train_loader)
        avg_corr = total_corr / len(train_loader)
        self.scheduler.step()

        print(f"Epoch [{epoch+1}/{self.num_epochs}], Spearman: {avg_corr:.6f} Loss: {avg_loss:.6f}")
        self.save_weights('resources', epoch+1, self.flavor, avg_corr)
        return avg_loss
        

    def fit(self, X_train, y_train, batch_size=128, num_epochs=100, lr=0.001, log_dir='./logs', flavor='all'):
        self.flavor = flavor
        self.batch_size = batch_size
        self.batch_step = 0
        self.process = str(os.getpid())
        self.train()
        self.pca = PCA(n_components=2)
        _ = self.pca.fit_transform(y_train)
        print("y_train.shape", y_train.shape)
        n_samples = min(1000, y_train.shape[0])
        self.subsample_indices = np.random.choice(range(y_train.shape[0]), size=n_samples, replace=False)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
   
        self.optimizer = optim.Adam(self.parameters(), lr=lr)
        self.scaler = GradScaler()  # For mixed precision training
        
        train_dataset = CustomDataset(X_train, y_train, transform=None)  # No transform needed
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        
        # REX Scheduler
        total_steps = num_epochs * len(train_loader)
        self.scheduler = REXScheduler(self.optimizer, initial_lr=lr, final_lr=lr*0.01, total_steps=total_steps)
        
        self.num_epochs = num_epochs      
        for epoch in tqdm(range(self.num_epochs), desc="Epochs"):
            avg_loss = self.fit_epoch(train_loader, epoch)

    def fit_epoch(self, train_loader, epoch):
        self.train()
        self.epoch = epoch
        total_loss = 0
        total_corr = 0
        for batch_idx, (X_batch, y_batch) in enumerate(tqdm(train_loader, desc="Batches", leave=False)):
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            loss = self.fit_batch(X_batch, y_batch, batch_idx)
            total_loss += loss
            total_corr += self.spearman_corr
            Batch = epoch * len(train_loader) + batch_idx
   
        avg_loss = total_loss / len(train_loader)
        avg_corr = total_corr / len(train_loader)
        self.scheduler.step()

        print(f"Epoch [{epoch+1}/{self.num_epochs}], Spearman: {avg_corr:.6f} Loss: {avg_loss:.6f}")
        self.save_weights('resources', epoch+1, self.flavor, avg_corr)
        return avg_loss
        
    def fit_batch(self, X_batch, y_batch, batch_idx):
        self.batch_step += 1
        self.optimizer.zero_grad()
        
        with autocast():
            yhat_batch = self(X_batch)
            loss = self.combined_loss(yhat_batch, y_batch)
        
        self.scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        
        loss_value = loss.item()
        del loss, yhat_batch
        gc.collect()
        torch.cuda.empty_cache()
        return loss_value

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
        model.eval()
        return model