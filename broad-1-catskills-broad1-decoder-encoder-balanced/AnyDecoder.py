import torch
import spatialdata as sd
import torch, io, timm
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

class AnyDecoder:
    def __init__(self, input_dim=2048, output_dim=460, model_name='resnet'):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._build_model()

    def _build_model(self):
        if self.model_name == 'mlp':
            return self._build_mlp()
        elif self.model_name == 'ridge':
            return Ridge(solver='lsqr', alpha=1.0, random_state=42, fit_intercept=False, max_iter=1000)
        elif self.model_name == 'transformer':
            return self._build_transformer()
        elif self.model_name == 'resnet':
            return self._build_resnet()
        elif self.model_name == 'vit':
            return self._build_vit()
        else:
            raise ValueError(f"Unknown model name: {self.model_name}")

    def _build_mlp(self):
        hidden_dims = [1024, 512, 256]
        layers = []
        prev_dim = self.input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.Dropout(0.2))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, self.output_dim))
        return nn.Sequential(*layers)

    def _build_transformer(self):
        class TransformerDecoder(nn.Module):
            def __init__(self, input_dim, output_dim, num_layers=6, nhead=8):
                super().__init__()
                self.input_proj = nn.Linear(input_dim, 512)
                decoder_layer = nn.TransformerDecoderLayer(d_model=512, nhead=nhead)
                self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
                self.output_proj = nn.Linear(512, output_dim)

            def forward(self, x):
                x = self.input_proj(x).unsqueeze(0)
                output = self.transformer_decoder(x, x)
                return self.output_proj(output.squeeze(0))

        return TransformerDecoder(self.input_dim, self.output_dim)

    def _build_resnet(self):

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
            def __init__(self, input_dim, output_dim):
                super().__init__()
                self.input_proj = nn.Linear(input_dim, 512)
                self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
                self.bn1 = nn.BatchNorm1d(64)
                self.layer1 = self._make_layer(64, 64, 2)
                self.layer2 = self._make_layer(64, 128, 2, stride=2)
                self.layer3 = self._make_layer(128, 256, 2, stride=2)
                self.layer4 = self._make_layer(256, 512, 2, stride=2)
                self.avgpool = nn.AdaptiveAvgPool1d(1)
                self.fc = nn.Linear(512, output_dim)
        
            def _make_layer(self, in_channels, out_channels, num_blocks, stride=1):
                layers = []
                layers.append(ResidualBlock1D(in_channels, out_channels, stride))
                for _ in range(1, num_blocks):
                    layers.append(ResidualBlock1D(out_channels, out_channels))
                return nn.Sequential(*layers)
        
            def forward(self, x):
                x = self.input_proj(x)
                x = x.unsqueeze(1)  # Add channel dimension
                x = F.relu(self.bn1(self.conv1(x)))
                x = self.layer1(x)
                x = self.layer2(x)
                x = self.layer3(x)
                x = self.layer4(x)
                x = self.avgpool(x)
                x = x.view(x.size(0), -1)
                x = self.fc(x)
                return x

        return ResNetDecoder(self.input_dim, self.output_dim)
    
    def _build_vit(self):
        
        class ViTDecoder(nn.Module):
            def __init__(self, input_dim, output_dim):
                super().__init__()
                self.input_proj = nn.Linear(input_dim, 768)
                self.vit = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=output_dim)
                self.vit.patch_embed = nn.Linear(768, self.vit.embed_dim)
                num_patches = 1
                self.vit.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, self.vit.embed_dim))
        
            def forward(self, x):
                x = self.input_proj(x)
                x = x.unsqueeze(1)  # Add sequence dimension [batch_size, 1, 768]
                return self.vit(x)


        return ViTDecoder(self.input_dim, self.output_dim)
        
    def NormLoss(self, y_pred, y):
        distances = torch.norm(y_pred - y, dim=1)
        return torch.sum(distances)

    def train(self):
        self.model.train()

    def eval(self):
        self.model.eval()

    def fit(self, X_train_scaled, y_train, max_iter=1000, batch_size = 12000):
        if self.model_name == 'ridge':
            self.model.fit(X_train_scaled, y_train)
        else:
            self.model.to(self.device)
            try:
                writer = SummaryWriter(log_dir=f'../logs/decoders/{self.model_name}')
            except:
                writer = None
            
            criterion = self.NormLoss
            optimizer = optim.Adam(self.model.parameters(), lr=0.00025, weight_decay=1e-5)
            scheduler = ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)
            scaler = GradScaler()
            self.model.train()
            batch_size
            num_batches = len(X_train_scaled) // batch_size
            last_batch_size = len(X_train_scaled) % batch_size
            if last_batch_size > 0:
                num_batches += 1
            print("train decoder: batch size = ", batch_size, "iterations = ", max_iter, "num_batches in ieration = ", num_batches)
            for epoch in tqdm(range(max_iter), total=max_iter):
                total_loss = 0
                indices = torch.randperm(len(X_train_scaled))
                X_train_scaled = X_train_scaled[indices]
                y_train = y_train[indices]
                for i in range(num_batches):
                    start_idx = i * batch_size
                    end_idx = start_idx + batch_size
                    batch_X = torch.FloatTensor(X_train_scaled[start_idx:end_idx]).to(self.device)
                    batch_y = torch.FloatTensor(y_train[start_idx:end_idx]).to(self.device)
                    print("batch_X size", batch_X.shape)                           
                    optimizer.zero_grad()
                    with torch.amp.autocast('cuda', dtype=torch.float16):
                        outputs = self.model(batch_X)
                        loss = criterion(outputs, batch_y)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    total_loss += loss.item()
            
                avg_loss = total_loss / num_batches
                scheduler.step(avg_loss)
                if writer is not None:
                    writer.add_scalar(f'Loss/{self.model_name}', avg_loss, epoch)
                    writer.add_scalar(f'LR/{self.model_name}', scheduler.get_last_lr()[0], epoch)
                if (epoch + 1) % 100 == 0:
                    print(f'Epoch [{epoch+1}/{max_iter}], Average Loss: {avg_loss:.6f}')
            del optimizer
            if writer is not None:
                writer.close()

    def predict(self, X_scaled):
        if self.model_name == 'ridge':
            return self.model.predict(X)
        else:
            self.model.eval()
            self.model.to(self.device)
            X_tensor = torch.FloatTensor(X_scaled).to(self.device)
            with torch.no_grad():
                preds = self.model(X_tensor)
            return preds.cpu().numpy()

    def save_model(self, path):
        if self.model_name == 'ridge':
            import joblib
            joblib.dump(self.model, path)
        else:
            torch.save(self.model.state_dict(), path)

    def load_model(self, path):
        if self.model_name == 'ridge':
            import joblib
            self.model = joblib.load(path)
        else:
            state_dict = torch.load(path, map_location='cpu')
            self.model.load_state_dict(state_dict)