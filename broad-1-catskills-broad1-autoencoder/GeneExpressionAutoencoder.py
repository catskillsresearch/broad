import torch, os, math
import torch.nn as nn
import torch.optim as optim
from tqdm.auto import tqdm
import numpy as np
from AnyEncoder import AnyEncoder
from ResNetDecoder import ResNetDecoder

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

    def fit(self, X_train, y_train, batch_size=128, num_epochs=100, lr=0.001):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        if 1: # debug
            batch_size = 16
            X_train = X_train[0:20*batch_size]
            y_train = y_train[0:20*batch_size]
            epochs = 1
        with torch.amp.autocast('cuda', dtype=self.encoder.precision):
            optimizer = optim.Adam(self.parameters(), lr=lr)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)
            euclidean_loss = nn.PairwiseDistance(p=2)
            
            num_batches = math.ceil(len(X_train) / batch_size)
            print("num_batches = ", num_batches)
            
            for epoch in tqdm(range(num_epochs), desc="Epochs"):
                total_loss = 0
                for batch_idx in tqdm(range(num_batches), desc="Batches", leave=False):
        
                    i_from = batch_idx * batch_size
                    i_to = (batch_idx + 1) * batch_size
                    
                    X_batch = torch.func.vmap(self.encoder.eval_transforms)(torch.from_numpy(X_train[i_from:i_to]).to(self.device, dtype=torch.float32))
                    y_batch = torch.from_numpy(y_train[i_from:i_to]).to(self.device, dtype=torch.float32)
                    optimizer.zero_grad()
                    yhat_batch = self(X_batch)
                    loss = euclidean_loss(yhat_batch, y_batch).mean()
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                    print(f"Epoch [{epoch+1}/{num_epochs}], Batch {batch_idx} Euclidean Distance: {float(loss):.6f}")
                avg_loss = total_loss / num_batches
                scheduler.step(avg_loss)
                
                print(f"Epoch [{epoch+1}/{num_epochs}], Average Euclidean Distance: {avg_loss:.6f}")

    def predict(self, X_train, batch_size=128):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.eval()
        self.to(self.device)
        y_pred = []
        
        with torch.no_grad():
            for i in range(0, len(X_train), batch_size):
                X_batch = X_train[i:i+batch_size]
                X_batch_tensor = torch.func.vmap(self.encoder.eval_transforms)(torch.from_numpy(X_batch).to(self.device, dtype=torch.float32))
                
                with torch.amp.autocast('cuda', dtype=self.encoder.precision):
                    yhat_batch = self(X_batch_tensor)
                
                y_pred.append(yhat_batch.cpu().numpy())
        
        self.train()
        return np.concatenate(y_pred, axis=0)

    def set_encoder_trainable(self, trainable):
        for param in self.encoder.parameters():
            param.requires_grad = trainable

    def save_weights(self, save_dir):
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        torch.save(self.state_dict(), os.path.join(save_dir, 'autoencoder_model.pt'))
        torch.save(self.encoder.state_dict(), os.path.join(save_dir, 'encoder.pt'))
        torch.save(self.decoder.state_dict(), os.path.join(save_dir, 'decoder.pt'))
        
        print(f"Model weights saved in {save_dir}")

    def load_weights(self, load_dir):
        self.load_state_dict(torch.load(os.path.join(load_dir, 'autoencoder_model.pt'), weights_only=True))
        self.encoder.load_state_dict(torch.load(os.path.join(load_dir, 'encoder.pt'), weights_only=True))
        self.decoder.load_state_dict(torch.load(os.path.join(load_dir, 'decoder.pt'), weights_only=True))
        
        print(f"Model weights loaded from {load_dir}")

    @classmethod
    def load_for_prediction(cls, load_dir, **kwargs):
        model = cls(**kwargs)
        model.load_weights(load_dir)
        model.eval()
        return model
