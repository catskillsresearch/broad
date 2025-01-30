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
from torch.utils.tensorboard import SummaryWriter
from sklearn.decomposition import PCA
from scipy.stats import pearsonr
from pca_viz import pca_viz
from spearman_correlation import spearman_correlation_soft


class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, transform):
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

class AdaptiveLearningRateScheduler:
    def __init__(self, optimizer, initial_lr, min_lr=1e-6, max_lr=1.0, variance_window=100):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.min_lr = min_lr
        self.max_lr = max_lr
        self.variance_window = variance_window
        self.loss_history = []
        
    def step(self, loss):
        self.loss_history.append(loss)
        if len(self.loss_history) > self.variance_window:
            self.loss_history.pop(0)
            variance = np.var(self.loss_history)
            if variance > 0.1:  # High variance, reduce learning rate
                lr = max(self.min_lr, self.get_last_lr()[0] * 0.9)
            elif variance < 0.01:  # Low variance, increase learning rate
                lr = min(self.max_lr, self.get_last_lr()[0] * 1.1)
            else:
                return
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr

    def get_last_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]

class EarlyStopping:
    def __init__(self, patience=10, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

class CustomEncoder(nn.Module):
    def __init__(self, output_dim=320):
        super(CustomEncoder, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)
        
        self.inverted_residual_1 = self._make_layer(64, 32, 1, 1)
        self.inverted_residual_2 = self._make_layer(32, 48, 2, 2)
        self.inverted_residual_3 = self._make_layer(48, 64, 3, 2)
        self.inverted_residual_4 = self._make_layer(64, 96, 4, 2)
        self.inverted_residual_5 = self._make_layer(96, 128, 3, 1)
        self.inverted_residual_6 = self._make_layer(128, 192, 3, 2)
        self.inverted_residual_7 = self._make_layer(192, 320, 1, 1)
        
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
        x = self.lrelu(self.bn1(self.conv1(x)))
        
        x = self.inverted_residual_1(x)
        x = self.inverted_residual_2(x)
        x = self.inverted_residual_3(x)
        x = self.inverted_residual_4(x)
        x = self.inverted_residual_5(x)
        x = self.inverted_residual_6(x)
        x = self.inverted_residual_7(x)
        
        x = self.lrelu(self.bn_last(self.conv_last(x)))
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
            layers.append(nn.LeakyReLU(0.1, inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.LeakyReLU(0.1, inplace=True),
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
        out = F.leaky_relu(self.bn1(self.conv1(x)), 0.1)
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.leaky_relu(out, 0.1)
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
        x = F.leaky_relu(self.bn1(self.conv1(x)), 0.1)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = F.leaky_relu(self.fc1(x), 0.1)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, transform):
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

class GeneExpressionAutoencoder(nn.Module):
    def __init__(self, decoder_input_dim=320, decoder_output_dim=460):
        super(GeneExpressionAutoencoder, self).__init__()
        self.encoder = CustomEncoder(output_dim=decoder_input_dim)
        self.decoder = ResNetDecoder(input_dim=decoder_input_dim, output_dim=decoder_output_dim)
    
    def forward(self, x):
        encoded_features = self.encoder(x)
        gene_expression = self.decoder(encoded_features)
        return gene_expression
        
    def custom_loss(self, y_true, y_pred, alpha=0.5):
        # Calculate Spearman correlation loss
        spearman_loss = -spearman_correlation_soft(y_pred, y_true).mean()
        
        # Calculate Mean Squared Error
        mse_loss = F.mse_loss(y_pred, y_true)
        
        # Adjust alpha based on MSE value
        acceptable_level = 0.1
        if mse_loss < acceptable_level:
            alpha *= (mse_loss / acceptable_level)  # Decrease influence of MSE
        
        # Combine losses with adjusted alpha
        total_loss = alpha * mse_loss + (1 - alpha) * spearman_loss

        self.mse = mse_loss
        self.spearman = - spearman_loss
        
        return total_loss
    
    def fit_batch(self, X_batch, y_batch, batch_idx):
        self.batch_step += 1
        self.optimizer.zero_grad()
        
        yhat_batch = self(X_batch)
        loss = self.custom_loss(y_batch, yhat_batch)
        
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        
        # Optimizer step
        self.optimizer.step()
        
        loss_value = loss.item()
        del loss, yhat_batch
            
        self.writer.add_scalar(f'{self.process}/batch/Loss', loss_value, self.batch_step)
        self.writer.add_scalar(f'{self.process}/batch/Spearman', self.spearman, self.batch_step)
        self.writer.add_scalar(f'{self.process}/batch/MSE', self.mse, self.batch_step)
        self.writer.flush()
        return loss_value

    def fit_epoch(self, train_loader, epoch):
        self.train()
        self.epoch = epoch
        total_loss = 0
        
        for batch_idx, (X_batch, y_batch) in enumerate(train_loader):
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            loss = self.fit_batch(X_batch, y_batch, batch_idx)
            total_loss += loss
            
            Batch = epoch * len(train_loader) + batch_idx
            self.writer.add_scalar(f'{self.process}/batch/Loss', loss, Batch)
        
        avg_loss = total_loss / len(train_loader)
        self.scheduler.step(avg_loss)
        
        self.writer.add_scalar(f'{self.process}/epoch/Loss', avg_loss, epoch)
        self.writer.add_scalar(f'{self.process}/epoch/LR', self.scheduler.get_last_lr()[0], epoch)
        self.writer.flush()
        print(f"Epoch [{epoch+1}/{self.num_epochs}], Loss: {avg_loss:.6f}")
        
        return avg_loss
 
    def fit(self, X_train, y_train, batch_size=128, num_epochs=100, lr=0.001, log_dir='./logs'):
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
    
        self.optimizer = optim.Adam(self.parameters(), lr=lr, weight_decay=1e-5)
    
        train_dataset = CustomDataset(X_train, y_train, transform=None)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
        
        self.scheduler = AdaptiveLearningRateScheduler(self.optimizer, initial_lr=lr)
        
        self.num_epochs = num_epochs
        
        self.writer = SummaryWriter(log_dir)
        
        early_stopping = EarlyStopping(patience=10, min_delta=0)
        best_loss = float('inf')
        
        for epoch in tqdm(range(self.num_epochs), desc="Epochs"):
            avg_loss = self.fit_epoch(train_loader, epoch)
            
            early_stopping(avg_loss)
            if early_stopping.early_stop:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
            
            if avg_loss < best_loss:
                best_loss = avg_loss
                self.save_weights('resources', epoch+1)
                print(f"Saved best model at epoch {epoch+1} with loss: {best_loss:.6f}")
        
        self.writer.close()
        print(f"Training completed. Best loss: {best_loss:.6f}")

    def predict(self, X_batch):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.eval()
        self.to(self.device)
        with torch.no_grad():
            if X_batch.dim() == 4 and X_batch.shape[1] != 3:
                X_batch = X_batch.permute(0, 3, 1, 2)
            elif X_batch.dim() == 3:
                X_batch = X_batch.unsqueeze(1)
            X_batch = X_batch.to(self.device).float()
            yhat_batch = self(X_batch)
        return yhat_batch.to('cpu').numpy()

    def save_weights(self, save_dir, epoch):
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # Move model to CPU before saving
        self.cpu()
        
        torch.save(self.state_dict(), os.path.join(save_dir, f'autoencoder_model_{epoch}.pt'))
        torch.save(self.encoder.state_dict(), os.path.join(save_dir, f'encoder_{epoch}.pt'))
        torch.save(self.decoder.state_dict(), os.path.join(save_dir, f'decoder_{epoch}.pt'))
        
        # Move model back to GPU if needed
        self.to(self.device)
        
        print(f"[{epoch+1}] Model weights saved in {save_dir}")
    
    def load_weights(self, load_dir, epoch=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        extension = f'_{epoch}' if epoch else ''
        gan_fn, enc_fn, dec_fn = f'autoencoder_model{extension}.pt', f'encoder{extension}.pt', f'decoder{extension}.pt'
        
        # Load weights to CPU first
        self.load_state_dict(torch.load(os.path.join(load_dir, gan_fn), map_location='cpu'))
        self.encoder.load_state_dict(torch.load(os.path.join(load_dir, enc_fn), map_location='cpu'))
        self.decoder.load_state_dict(torch.load(os.path.join(load_dir, dec_fn), map_location='cpu'))
        
        # Move model to appropriate device
        self.to(self.device)
        
        print(f"Model weights loaded from {load_dir}")

    @classmethod
    def load_for_prediction(cls, load_dir, epoch=None, **kwargs):
        model = cls(**kwargs)
        model.load_weights(load_dir, epoch)
        model.eval()
        return model

