import torch
import spatialdata as sd
import torch, io, timm
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter

class AnyDecoder:
    def __init__(self, input_dim=2048, output_dim=460, model_name='mlp'):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._build_model()
        self.scaler = StandardScaler()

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
        class ResNetDecoder(nn.Module):
            def __init__(self, input_dim, output_dim):
                super().__init__()
                self.resnet = timm.create_model('resnet18', pretrained=False, num_classes=output_dim)
                self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
                self.input_proj = nn.Linear(input_dim, 224*224)

            def forward(self, x):
                x = self.input_proj(x).view(-1, 1, 224, 224)
                return self.resnet(x)

        return ResNetDecoder(self.input_dim, self.output_dim)

    def _build_vit(self):
        class ViTDecoder(nn.Module):
            def __init__(self, input_dim, output_dim):
                super().__init__()
                self.vit = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=output_dim)
                self.input_proj = nn.Linear(input_dim, 3*224*224)

            def forward(self, x):
                x = self.input_proj(x).view(-1, 3, 224, 224)
                return self.vit(x)

        return ViTDecoder(self.input_dim, self.output_dim)

    def NormLoss(self, y_pred, y):
        distances = torch.norm(y_pred - y, dim=1)
        return torch.sum(distances)

    def fit(self, X_train, y_train, max_iter=1000):
        if self.model_name == 'ridge':
            self.model.fit(X_train, y_train)
        else:
            self.model.to(self.device)
            writer = SummaryWriter(log_dir=f'../logs/decoders/{self.model_name}')
            
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_train_tensor = torch.FloatTensor(X_train_scaled).to(self.device)
            y_train_tensor = torch.FloatTensor(y_train).to(self.device)
            
            criterion = self.NormLoss
            optimizer = optim.Adam(self.model.parameters(), lr=0.00025, weight_decay=1e-5)
            scheduler = ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)
            scaler = GradScaler()
            
            self.model.train()
            batch_size = len(X_train_tensor)
            num_batches = 1

            for epoch in range(max_iter):
                total_loss = 0
                indices = torch.randperm(len(X_train_tensor))
                X_train_tensor = X_train_tensor[indices]
                y_train_tensor = y_train_tensor[indices]
                batch_X = X_train_tensor
                batch_y = y_train_tensor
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
                writer.add_scalar(f'Loss/{self.model_name}', avg_loss, epoch)
                writer.add_scalar(f'LR/{self.model_name}', scheduler.get_last_lr()[0], epoch)
                if (epoch + 1) % 50 == 0:
                    print(f'Epoch [{epoch+1}/{max_iter}], Average Loss: {avg_loss:.6f}')
            del optimizer
            writer.close()

    def predict(self, X):
        if self.model_name == 'ridge':
            return self.model.predict(X)
        else:
            self.model.eval()
            self.model.to(self.device)
            X_scaled = self.scaler.transform(X)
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
            self.model.load_state_dict(torch.load(path))