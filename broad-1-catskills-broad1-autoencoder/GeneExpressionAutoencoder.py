import torch
import torch.nn as nn
import torch.optim as optim
from tqdm.auto import tqdm
import numpy as np
from torchvision import transforms
import torchvision.transforms.functional as TF
import torch.nn.functional as F
import os, math, timm, gc
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.decomposition import PCA
from scipy.stats import pearsonr
from pca_viz import pca_viz
from torch_optimizer import Apollo

class AnyEncoder(nn.Module):
    def __init__(self, weights_root, weights_path=None, **build_kwargs):
        super(AnyEncoder, self).__init__()
        self.weights_root = weights_root
        self.weights_path = weights_path
        self.model, self.eval_transforms, self.precision = self._build(weights_root, weights_path, **build_kwargs)
        self._freeze_layers()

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

    def _freeze_layers(self):
        for name, param in self.model.named_parameters():
            if 'blocks.4' not in name and 'blocks.5' not in name and 'blocks.6' not in name:
                param.requires_grad = False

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
        self.mse_loss = nn.MSELoss()
    
    def forward(self, x):
        encoded_features = self.encoder(x)
        gene_expression = self.decoder(encoded_features)
        return gene_expression

    def pearson_correlation_loss(self, y_pred, y_true):
        vx = y_pred - torch.mean(y_pred, dim=1, keepdim=True)
        vy = y_true - torch.mean(y_true, dim=1, keepdim=True)
        corr = torch.sum(vx * vy, dim=1) / (torch.sqrt(torch.sum(vx ** 2, dim=1)) * torch.sqrt(torch.sum(vy ** 2, dim=1)))
        return 1 - torch.mean(corr)

    def combined_loss(self, y_pred, y_true):  # Hyperparameter
        self.mse = self.mse_loss(y_pred, y_true)
        self.pearson_loss = self.pearson_correlation_loss(y_pred, y_true)
        self.pearson_corr = 1 - self.pearson_loss
        return (1 - self.alpha) * self.mse +  self.alpha * self.pearson_loss

    def fit_batch(self, X_train, y_train, batch_size, epoch, batch_idx):
        i_from = batch_idx * batch_size
        i_to = min((batch_idx + 1) * batch_size, len(X_train))
        
        X_batch = torch.func.vmap(self.encoder.eval_transforms)(torch.from_numpy(X_train[i_from:i_to]).to(self.device, dtype=torch.float32))
        y_batch = torch.from_numpy(y_train[i_from:i_to]).to(self.device, dtype=torch.float32)
        
        self.optimizer.zero_grad()
        
        with torch.amp.autocast('cuda'):
            yhat_batch = self(X_batch)
            loss = self.combined_loss(yhat_batch, y_batch)
        
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        
        self.total_loss += loss.item()
        self.total_corr += self.pearson_corr.item()
        Loss = float(loss.item())
        Rho = float(self.pearson_corr.item())
        Batch = epoch*batch_size + batch_idx
        self.writer.add_scalar(f'{self.process}/batch/Loss', Loss, Batch)
        self.writer.add_scalar(f'{self.process}/batch/Rho', Rho, Batch)
        
    def fit_epoch(self, X_train, y_train, batch_size, epoch):
        self.total_loss = 0
        self.total_corr = 0
        all_y_true = []
        all_y_pred = []
        for batch_idx in tqdm(range(self.num_batches), desc="Batches", leave=False):
            self.fit_batch(X_train, y_train, batch_size, epoch, batch_idx)
            with torch.no_grad():
                X_batch = torch.func.vmap(self.encoder.eval_transforms)(torch.from_numpy(X_train[batch_idx*batch_size:(batch_idx+1)*batch_size]).to(self.device, dtype=torch.float32))
                y_batch = y_train[batch_idx*batch_size:(batch_idx+1)*batch_size]

            if 0:
                gc.collect()
                torch.cuda.empty_cache()
        if 0:
            gc.collect()
            torch.cuda.empty_cache()
        avg_loss = self.total_loss / self.num_batches
        avg_corr = self.total_corr / self.num_batches
        self.scheduler.step(avg_loss)

        pearson_loss = 1 - avg_corr
        avg_mse = (avg_loss - self.alpha * pearson_loss) / (1 - self.alpha)
               
        self.writer.add_scalar(f'{self.process}/epoch/Loss', avg_loss, epoch)
        self.writer.add_scalar(f'{self.process}/epoch/Pearson', avg_corr, epoch)
        self.writer.add_scalar(f'{self.process}/epoch/MSE', avg_mse, epoch)
        self.writer.add_scalar(f'{self.process}/epoch/LR', self.optimizer.param_groups[0]['lr'], epoch)
        
        print(f"Epoch [{epoch+1}/{self.num_epochs}], Loss: {avg_loss:.6f}, Correlation: {avg_corr:.6f}, MSE: {avg_mse:.6f}")
        X_train_subsample = X_train[self.subsample_indices]
        yhat_train_subsample = self.predict(X_train_subsample)
        self.train()
        yhat_pca = self.pca.transform(yhat_train_subsample)
        pca_viz(self.y_pca, yhat_pca, epoch+1, avg_corr, avg_loss, avg_mse)
        self.save_weights('resources', epoch+1)
        
    def fit(self, X_train, y_train, batch_size=128, num_epochs=100, lr=0.001, alpha = 0.5, log_dir='./logs'):
        self.process = str(os.getpid())
        self.train()
        self.alpha = alpha
        self.pca = PCA(n_components=2)
        _ = self.pca.fit_transform(y_train)
        print("y_train.shape", y_train.shape)
        n_samples = min(1000, y_train.shape[0])
        self.subsample_indices = np.random.choice(range(y_train.shape[0]), size=n_samples, replace=False)
        self.y_pca = self.pca.fit_transform(y_train[self.subsample_indices])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
        self.scaler = torch.cuda.amp.GradScaler()

        # Choice of optimizer is a hyperparameter
        if 0:
            self.optimizer = optim.Adam(self.parameters(), lr=lr)
        else:
            self.optimizer = Apollo(
                    self.parameters(),
                    lr=lr,
                    beta=0.9,
                    eps=1e-4,
                    warmup=0,
                    init_lr=0.01,
                    weight_decay=0
                )

        # Choice of learning rate scheduler is a hyperparameter
        T_0 = 10
        T_mult = 2
        self.scheduler = CosineAnnealingWarmRestarts(self.optimizer, T_0=T_0, T_mult=T_mult)
        
        self.num_epochs = num_epochs
        
        self.writer = SummaryWriter(log_dir)
        
        self.num_batches = math.ceil(len(X_train) / batch_size)
        print("num_batches = ", self.num_batches)
        
        for epoch in tqdm(range(self.num_epochs), desc="Epochs"):
            self.fit_epoch(X_train, y_train, batch_size, epoch)
        
        self.writer.close()

        if 0:
            gc.collect()
            torch.cuda.empty_cache()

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

