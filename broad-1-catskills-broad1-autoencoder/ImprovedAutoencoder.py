# https://claude.ai/chat/05f31ef7-4cf7-4b82-a18d-4cb26f9fa858

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import numpy as np
import torch.nn.functional as F
import os
from torch.utils.tensorboard import SummaryWriter
from sklearn.decomposition import PCA
from differentiable_spearmanr import differentiable_spearmanr
from torch.cuda.amp import GradScaler
from torch.cuda import Stream

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, conditions=None, transform=None):
        self.X = torch.from_numpy(X).permute(0, 3, 1, 2).float()
        self.y = torch.from_numpy(y).float()
        self.conditions = torch.tensor(conditions) if conditions is not None else None
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        if self.transform:
            x = self.transform(x)
        if self.conditions is not None:
            return x, y, self.conditions[idx]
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
            if variance > 0.1:
                lr = max(self.min_lr, self.get_last_lr()[0] * 0.9)
            elif variance < 0.01:
                lr = min(self.max_lr, self.get_last_lr()[0] * 1.1)
            else:
                return
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr

    def get_last_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]

class EarlyStopping:
    def __init__(self, best_loss, patience=10, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = best_loss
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

class EnhancedEncoder(nn.Module):
    def __init__(self, output_dim=512):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 128, kernel_size=3, stride=1, padding=1)
        self.ln1 = nn.LayerNorm([128, 32, 32])
        
        self.blocks = nn.ModuleList([
            InvertedResidual(128, 64, 1, 6),
            InvertedResidual(64, 96, 2, 6),
            InvertedResidual(96, 128, 2, 6),
            InvertedResidual(128, 192, 2, 6),
            InvertedResidual(192, 256, 2, 6),
            InvertedResidual(256, 384, 1, 6),
            InvertedResidual(384, 512, 1, 6)
        ])
        
        self.attention = nn.MultiheadAttention(512, 8)
        self.ln_final = nn.LayerNorm([512])
        self.proj = nn.Linear(512, output_dim)
        
    def forward(self, x):
        features = []
        x = self.ln1(self.conv1(x))
        
        for block in self.blocks:
            x = block(x)
            features.append(x)
            
        x = x.flatten(2).permute(2, 0, 1)
        x, _ = self.attention(x, x, x)
        x = x.permute(1, 2, 0).mean(dim=2)
        x = self.ln_final(x)
        return self.proj(x), features

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        layers = []
        if expand_ratio != 1:
            layers.append(nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.GELU())
            
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class EnhancedDecoder(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, 512)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=512, 
            nhead=8, 
            dim_feedforward=2048,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.condition_embedding = nn.Embedding(3, 64)
        
        # Adjust input size for first FC layer based on whether conditions are used
        fc_input_size = 512 + 64  # Base size plus condition embedding
        
        self.fc_layers = nn.ModuleList([
            nn.Linear(fc_input_size, 1024),
            nn.Linear(1024, 1024),
            nn.Linear(1024, output_dim)
        ])
        self.dropouts = nn.ModuleList([nn.Dropout(0.2) for _ in range(3)])
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(1024),
            nn.LayerNorm(1024),
            nn.LayerNorm(output_dim)
        ])
        self.epoch_step = 0
        self.batch_step = 0
        
    def forward(self, x, condition_idx=None, encoder_features=None):
        x = self.input_proj(x)
        x = x.unsqueeze(1)
        x = self.transformer(x)
        x = x.squeeze(1)
        
        # Add condition embedding if provided
        if condition_idx is not None:
            condition = self.condition_embedding(condition_idx)
            x = torch.cat([x, condition], dim=-1)
        else:
            # Add zero padding to match expected dimension
            zero_padding = torch.zeros(x.shape[0], 64, device=x.device)
            x = torch.cat([x, zero_padding], dim=-1)
        
        # Pass through FC layers
        for fc, dropout, ln in zip(self.fc_layers[:-1], self.dropouts, self.layer_norms[:-1]):
            x = ln(F.gelu(dropout(fc(x))))
        
        return self.layer_norms[-1](self.fc_layers[-1](x))

class ImprovedAutoencoder(nn.Module):
    def __init__(self, decoder_input_dim=512, decoder_output_dim=460):
        super().__init__()
        self.encoder = EnhancedEncoder(decoder_input_dim)
        self.decoder = EnhancedDecoder(decoder_input_dim, decoder_output_dim)
        self.batch_step = 0
        self.epoch_step = 0
        self.best_loss= float('inf')
        self.stream = Stream()
        
    def forward(self, x, condition_idx=None):
        encoded, features = self.encoder(x)
        return self.decoder(encoded, condition_idx, features)
        
    def custom_loss(self, y_true, y_pred, alpha=0.3):
        spearman = -differentiable_spearmanr(y_pred, y_true, 1.0).mean()
        mse = F.mse_loss(y_pred, y_true)
        kl_loss = self.compute_kl_loss(y_pred, y_true)
        contrastive_loss = self.compute_contrastive_loss(y_pred, y_true)
        
        # Dynamic weighting based on training progress
        alpha = min(0.5, alpha + self.batch_step / 10000)
        beta = 0.1 * np.exp(-self.batch_step / 5000)  # KL weight annealing
        gamma = 0.1  # Contrastive weight
        
        total_loss = alpha * mse + (1 - alpha) * spearman + beta * kl_loss + gamma * contrastive_loss
        
        self.mse = mse
        self.spearman = -spearman
        return total_loss
        
    def compute_kl_loss(self, pred, true):
        pred = F.softmax(pred, dim=1)
        true = F.softmax(true, dim=1)
        return F.kl_div(pred.log(), true, reduction='batchmean')
    
    def compute_contrastive_loss(self, pred, true, temperature=0.1):
        pred_norm = F.normalize(pred, dim=1)
        true_norm = F.normalize(true, dim=1)
        logits = torch.matmul(pred_norm, true_norm.t()) / temperature
        labels = torch.arange(pred.shape[0], device=pred.device)
        return F.cross_entropy(logits, labels)
    
    def fit_batch(self, X_batch, y_batch, condition_idx=None):
        self.batch_step += 1
        self.optimizer.zero_grad()
        
        yhat_batch = self(X_batch, condition_idx)
        loss = self.custom_loss(y_batch, yhat_batch)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        loss_value = loss.item()
        
        if hasattr(self, 'writer'):
            self.writer.add_scalar(f'{self.process}/batch/Loss', loss_value, self.batch_step)
            self.writer.add_scalar(f'{self.process}/batch/Spearman', self.spearman, self.batch_step)
            self.writer.add_scalar(f'{self.process}/batch/MSE', self.mse, self.batch_step)
            self.writer.flush()
        if self.batch_step % 50 == 0:
            print(f"[{self.batch_step}] loss {loss_value} spearman {self.spearman} mse {self.mse}")
        return loss_value

    def fit_epoch(self, train_loader):
        self.train()
        self.epoch_step += 1
        total_loss = 0
        
        with torch.amp.autocast('cuda'):
            for batch_idx, batch_data in enumerate(train_loader):
                X_batch, y_batch = batch_data[:2]
                condition_idx = batch_data[2] if len(batch_data) > 2 else None
                
                X_batch = X_batch.to(self.device, non_blocking=True)
                y_batch = y_batch.to(self.device, non_blocking=True)
                if condition_idx is not None:
                    condition_idx = condition_idx.to(self.device, non_blocking=True)
                
                loss = self.fit_batch(X_batch, y_batch, condition_idx)
                total_loss += loss
                       
        avg_loss = total_loss / len(train_loader)
        self.scheduler.step(avg_loss)

        if hasattr(self, 'writer'):
            self.writer.add_scalar(f'{self.process}/epoch/Loss', avg_loss, self.epoch_step)
            self.writer.add_scalar(f'{self.process}/epoch/LR', self.scheduler.get_last_lr()[0], self.epoch_step)
            self.writer.flush()
        print(f"[{self.epoch_step}] avg loss {avg_loss} best loss {self.best_loss}")
        return avg_loss
 
    def fit(self, X_train, y_train, conditions=None, batch_size=128, num_epochs=100, lr=0.001, log_dir='./logs'):
        self.batch_size = batch_size
        self.process = str(os.getpid())
        self.train()
        
        self.device = torch.device("cuda")
        self.to(self.device)
        
        self.optimizer = optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        self.scaler = GradScaler()
        
        train_dataset = CustomDataset(X_train, y_train, conditions)
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True,
            num_workers=16,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=4,
            drop_last=True
        )
        
        self.scheduler = AdaptiveLearningRateScheduler(self.optimizer, initial_lr=lr)
        self.num_epochs = num_epochs
        self.writer = SummaryWriter(log_dir)
        early_stopping = EarlyStopping(self.best_loss, patience=8, min_delta=0)

        for epoch in tqdm(range(self.num_epochs), desc="Epochs"):
            total_loss = 0
            self.train()
            
            with torch.cuda.stream(self.stream):
                for batch_idx, batch_data in enumerate(train_loader):
                    X_batch, y_batch = batch_data[:2]
                    condition_idx = batch_data[2] if len(batch_data) > 2 else None
                    
                    # Prefetch next batch
                    if batch_idx + 1 < len(train_loader):
                        next_batch = next(iter(train_loader))
                        next_X = next_batch[0].pin_memory().to(self.device, non_blocking=True)
                        next_y = next_batch[1].pin_memory().to(self.device, non_blocking=True)
                    
                    X_batch = X_batch.to(self.device, non_blocking=True)
                    y_batch = y_batch.to(self.device, non_blocking=True)
                    if condition_idx is not None:
                        condition_idx = condition_idx.to(self.device, non_blocking=True)
                    
                    self.optimizer.zero_grad(set_to_none=True)
                    
                    with torch.amp.autocast('cuda'):
                        yhat_batch = self(X_batch, condition_idx)
                        loss = self.custom_loss(y_batch, yhat_batch)
                    
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    
                    total_loss += loss.item()
                    self.batch_step += 1
                    
                    # Reduce logging frequency
                    if batch_idx % 200 == 0:
                        with torch.no_grad():
                            self.writer.add_scalar(f'{self.process}/batch/Loss', loss.item(), self.batch_step)
                            self.writer.add_scalar(f'{self.process}/batch/Spearman', self.spearman, self.batch_step)
                            self.writer.add_scalar(f'{self.process}/batch/MSE', self.mse, self.batch_step)
                    
                    torch.cuda.synchronize()

            # Move scheduler step to epoch level
            avg_loss = total_loss / len(train_loader)
            self.scheduler.step(avg_loss)
            
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self.save_weights('resources', self.epoch_step)
            
            early_stopping(avg_loss)
            if early_stopping.early_stop:
                break
            
            self.writer.add_scalar(f'{self.process}/epoch/Loss', avg_loss, self.epoch_step)
            self.writer.add_scalar(f'{self.process}/epoch/LR', self.scheduler.get_last_lr()[0], self.epoch_step)
            self.epoch_step += 1
        
        self.writer.close()
    
    def predict(self, X_batch, conditions=None):
        self.eval()
        with torch.no_grad():
            if isinstance(X_batch, np.ndarray):
                X_batch = torch.from_numpy(X_batch).permute(0, 3, 1, 2)
            X_batch = X_batch.to(self.device).float()
            
            if conditions is not None:
                conditions = torch.tensor(conditions, device=self.device)
            
            yhat_batch = self(X_batch, conditions)
        return yhat_batch.cpu().numpy()
    
    def save_weights(self, save_dir, epoch):
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        self.eval()  # Switch to eval mode before saving
        with torch.no_grad():
            cpu_state = {k: v.cpu() for k, v in self.state_dict().items()}
            torch.save(cpu_state, os.path.join(save_dir, f'autoencoder_model_{epoch}.pt'))
            torch.save({k: v.cpu() for k, v in self.encoder.state_dict().items()}, 
                      os.path.join(save_dir, f'encoder_{epoch}.pt'))
            torch.save({k: v.cpu() for k, v in self.decoder.state_dict().items()}, 
                      os.path.join(save_dir, f'decoder_{epoch}.pt'))
        self.train()  # Switch back to training mode
        print(f"[{epoch}] save weights")
    
    def load_weights(self, load_dir, epoch=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        extension = f'_{epoch}' if epoch else ''
        gan_fn, enc_fn, dec_fn = f'autoencoder_model{extension}.pt', f'encoder{extension}.pt', f'decoder{extension}.pt'
        
        try:
            self.load_state_dict(torch.load(os.path.join(load_dir, gan_fn), map_location='cpu'))
            self.encoder.load_state_dict(torch.load(os.path.join(load_dir, enc_fn), map_location='cpu'))
            self.decoder.load_state_dict(torch.load(os.path.join(load_dir, dec_fn), map_location='cpu'))
            self.to(self.device)
            print(f"Model weights loaded from {load_dir}")
        except Exception as e:
            print(f"Error loading weights: {str(e)}")
            raise
    
    @classmethod
    def load_for_prediction(cls, load_dir, epoch=None, **kwargs):
        model = cls(**kwargs)
        model.load_weights(load_dir, epoch)
        model.eval()
        return model