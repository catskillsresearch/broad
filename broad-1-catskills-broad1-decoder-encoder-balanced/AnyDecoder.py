import spatialdata as sd
import torch, io, timm
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from ResNetDecoder import ResNetDecoder

class AnyDecoder:
    def __init__(self, input_dim=2048, output_dim=460, model_name='resnet'):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ResNetDecoder(self.input_dim, self.output_dim)
      
    def NormLoss(self, y_pred, y):
        distances = torch.norm(y_pred - y, dim=1)
        return torch.sum(distances)

    def train(self):
        self.model.train()

    def eval(self):
        self.model.eval()

    def fit(self, X_train_scaled, y_train, max_iter=1000, batch_size = 12000):
        self.model.to(self.device)
        try:
            writer = SummaryWriter(log_dir=f'../logs/decoders/{self.model_name}')
        except:
            writer = None
        
        criterion = self.NormLoss
        optimizer = optim.Adam(self.model.parameters(), lr=0.00025, weight_decay=1e-5)
        scheduler = ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)
        grad_scaler = GradScaler()
        self.model.train()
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
                optimizer.zero_grad()
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                grad_scaler.step(optimizer)
                grad_scaler.update()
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
        self.model.eval()
        self.model.to(self.device)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        with torch.no_grad():
            preds = self.model(X_tensor)
        return preds.cpu().numpy()

    def save_model(self, path):
        torch.save(self.model.state_dict(), path)

    def load_model(self, path):
        state_dict = torch.load(path, map_location='cpu')
        self.model.load_state_dict(state_dict)