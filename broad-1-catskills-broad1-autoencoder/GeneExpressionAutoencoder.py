import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
import numpy as np
from torchvision import transforms
import torchvision.transforms.functional as TF
import torch.nn.functional as F
import os, math, timm, gc
from torch.utils.tensorboard import SummaryWriter
from sklearn.decomposition import PCA
from scipy.stats import pearsonr
from pca_viz import pca_viz
from spearman_correlation import spearman_correlation_soft

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, transform):
        self.X = X
        self.y = y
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

class AnyEncoder(nn.Module):
    def __init__(self, weights_root, weights_path=None, **build_kwargs):
        super(AnyEncoder, self).__init__()
        self.weights_root = weights_root
        self.weights_path = weights_path
        self.model, self.eval_transforms, self.precision = self._build(weights_root, weights_path, **build_kwargs)

    def _build(
        self,
        weights_root,
        weights_path=None,
        timm_kwargs={"features_only": True, "out_indices": [-1], "num_classes": 0},
        pool=True
    ):
        model_name = weights_root.split('.')[0]
        pretrained = False

        if pretrained:
            print(f"Loading pretrained {model_name} from internet")
        else:
            print(f"Loading {model_name} offline from weights path: {weights_path}")

        model = timm.create_model(weights_root, pretrained=pretrained, **timm_kwargs)

        if not pretrained and weights_path and os.path.exists(weights_path):
            checkpoint = torch.load(weights_path, map_location='cpu', weights_only=True)
            model_state_dict = model.state_dict()
            checkpoint = {k: v for k, v in checkpoint.items() if k in model_state_dict}
            model.load_state_dict(checkpoint, strict=False)
        elif not pretrained and weights_path:
            print(f"\n!!! WARNING: The specified weights file '{weights_path}' does not exist. The model will be initialized with random weights.\n")

        def input_transform(x):
            if isinstance(x, np.ndarray):
                x = torch.tensor(x, dtype=torch.float32)

            if x.shape != (32, 32, 3):
                raise ValueError(f"Expected shape (32, 32, 3), but got {x.shape}")

            x = x.permute(2, 0, 1)
            x = TF.normalize(x, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

            expected_size = model.default_cfg['input_size'][1]
            if expected_size != 32:
                x = TF.resize(x.unsqueeze(0), (expected_size, expected_size)).squeeze(0)
            
            return x

        eval_transform = transforms.Compose([input_transform])
        precision = torch.float16

        if pool:
            self.pool = nn.AdaptiveAvgPool2d(1)
        else:
            self.pool = None

        return model, eval_transform, precision

    def forward(self, x):
        out = self.forward_features(x)
        if self.pool:
            out = self.pool(out).squeeze(-1).squeeze(-1)
        return out

    def forward_features(self, x):
        out = self.model(x)
        if isinstance(out, (list, tuple)):
            out = out[-1]
        return out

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
    def __init__(self, 
                 model_path='resources/mobilenetv2_100.ra_in1k.pytorch_model.bin', 
                 encoder_weights_root='mobilenetv2_100.ra_in1k',  
                 decoder_input_dim=320, 
                 decoder_output_dim=460):
        super(GeneExpressionAutoencoder, self).__init__()
        self.encoder = AnyEncoder(weights_root=encoder_weights_root, weights_path=model_path)
        self.decoder = ResNetDecoder(input_dim=decoder_input_dim, output_dim=decoder_output_dim)
    
    def forward(self, x):
        encoded_features = self.encoder(x)
        gene_expression = self.decoder(encoded_features)
        return gene_expression

    def fit_batch(self, X_batch, y_batch):
        self.optimizer.zero_grad()
        
        with torch.amp.autocast('cuda'):
            yhat_batch = self(X_batch)
            loss = -spearman_correlation_soft(yhat_batch, y_batch).mean()
        
        self.scaler.scale(loss).backward()
        
        # Gradient clipping
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        
        self.scaler.step(self.optimizer)
        self.scaler.update()
        
        return loss.item()
        
    def fit_epoch(self, train_loader, epoch):
        self.train()
        total_loss = 0
        
        for batch_idx, (X_batch, y_batch) in enumerate(tqdm(train_loader, desc="Batches", leave=False)):
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            loss = self.fit_batch(X_batch, y_batch)
            total_loss += loss
            
            Batch = epoch * len(train_loader) + batch_idx
            self.writer.add_scalar(f'{self.process}/batch/Correlation', -loss, Batch)
        
        avg_loss = total_loss / len(train_loader)
        self.scheduler.step()
        
        self.writer.add_scalar(f'{self.process}/epoch/Correlation', -avg_loss, epoch)
        self.writer.add_scalar(f'{self.process}/epoch/LR', self.scheduler.get_last_lr()[0], epoch)
        self.writer.flush()
        print(f"Epoch [{epoch+1}/{self.num_epochs}], Loss: {avg_loss:.6f}")
        
        return avg_loss
        
    def fit(self, X_train, y_train, batch_size=128, num_epochs=100, lr=0.001, log_dir='./logs'):
        self.process = str(os.getpid())
        self.train()
        self.pca = PCA(n_components=2)
        _ = self.pca.fit_transform(y_train)
        print("y_train.shape", y_train.shape)
        n_samples = min(1000, y_train.shape[0])
        self.subsample_indices = np.random.choice(range(y_train.shape[0]), size=n_samples, replace=False)
        self.y_pca = self.pca.fit_transform(y_train[self.subsample_indices])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
        self.scaler = torch.cuda.amp.GradScaler()

        self.optimizer = optim.Adam(self.parameters(), lr=lr)

        # Create train loader
        train_dataset = CustomDataset(X_train, y_train, transform=self.encoder.eval_transforms)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)

        # REX Scheduler
        total_steps = num_epochs * len(train_loader)
        self.scheduler = REXScheduler(self.optimizer, initial_lr=lr, final_lr=lr*0.01, total_steps=total_steps)
        
        self.num_epochs = num_epochs
        
        self.writer = SummaryWriter(log_dir)
        
        for epoch in tqdm(range(self.num_epochs), desc="Epochs"):
            avg_loss = self.fit_epoch(train_loader, epoch)
            
            # Subsample evaluation
            X_train_subsample = X_train[self.subsample_indices]
            yhat_train_subsample = self.predict(X_train_subsample)
            yhat_pca = self.pca.transform(yhat_train_subsample)
            pca_viz(self.y_pca, yhat_pca, epoch+1, -avg_loss)
            
            self.save_weights('resources', epoch+1)
        
        self.writer.close()

    def predict(self, X_batch):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.eval()
        self.to(self.device)
        with torch.no_grad():
            X_batch_tensor = torch.func.vmap(self.encoder.eval_transforms)(torch.from_numpy(X_batch).to(self.device, dtype=torch.float32))
            with torch.amp.autocast('cuda'):
                yhat_batch = self(X_batch_tensor)
        return yhat_batch.to('cpu').numpy()

    def save_weights(self, save_dir, epoch):
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        torch.save(self.state_dict(), os.path.join(save_dir, f'autoencoder_model_{epoch}.pt'))
        torch.save(self.encoder.state_dict(), os.path.join(save_dir, f'encoder_{epoch}.pt'))
        torch.save(self.decoder.state_dict(), os.path.join(save_dir, f'decoder_{epoch}.pt'))
        
        print(f"Model weights saved in {save_dir}")
    
    def load_weights(self, load_dir, epoch = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        extension = f'_{epoch}' if epoch else ''
        gan_fn, enc_fn, dec_fn = f'autoencoder_model{extension}.pt', f'encoder{extension}.pt',  f'decoder{extension}.pt'
        self.load_state_dict(torch.load(os.path.join(load_dir, gan_fn), map_location=self.device)); print('loaded', gan_fn)
        self.encoder.load_state_dict(torch.load(os.path.join(load_dir, enc_fn), map_location=self.device)); print('loaded', enc_fn)
        self.decoder.load_state_dict(torch.load(os.path.join(load_dir,dec_fn), map_location=self.device)); print('loaded', dec_fn)
        
        print(f"Model weights loaded from {load_dir}")
    
    @classmethod
    def load_for_prediction(cls, load_dir, epoch = None, **kwargs):
        model = cls(**kwargs)
        model.load_weights(load_dir, epoch)
        model.eval()
        return model
