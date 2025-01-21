import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from AnyEncoder import AnyEncoder
from ResNetDecoder import ResNetDecoder
from Discriminator import Discriminator
from post_collate_fn import post_collate_fn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import numpy as np
from DataPrefetcher import DataPrefetcher

class GeneExpressionGAN(nn.Module):
    def __init__(self, 
                 model_path='resources/mobilenetv2_100.ra_in1k.pytorch_model.bin', 
                 encoder_weights_root='mobilenetv2_100.ra_in1k',  
                 decoder_input_dim=320, 
                 decoder_output_dim=460):
        super(GeneExpressionGAN, self).__init__()
        self.encoder = AnyEncoder(weights_root=encoder_weights_root, weights_path=model_path)
        self.decoder = ResNetDecoder(input_dim=decoder_input_dim, output_dim=decoder_output_dim)
        self.discriminator = Discriminator(decoder_output_dim)

    def forward(self, x):
        encoded_features = self.encoder(x)
        gene_expression = self.decoder(encoded_features)
        return gene_expression

    def set_encoder_trainable(self, trainable):
        for param in self.encoder.parameters():
            param.requires_grad = trainable

    def save_weights(self, save_dir):
        """
        Save the weights of the entire GAN model and its subcomponents.
        
        Example:
        
            gan_model.save_weights('path/to/save/directory')
        """
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # Save the entire model
        torch.save(self.state_dict(), os.path.join(save_dir, 'gan_model.pth'))
        
        # Save individual components
        torch.save(self.encoder.state_dict(), os.path.join(save_dir, 'encoder.pth'))
        torch.save(self.decoder.state_dict(), os.path.join(save_dir, 'decoder.pth'))
        torch.save(self.discriminator.state_dict(), os.path.join(save_dir, 'discriminator.pth'))
        
        print(f"Model weights saved in {save_dir}")

    def load_weights(self, load_dir, load_discriminator=True):
        """
        Load the weights of the entire GAN model and its subcomponents.

        Example:
        
            gan_model.load_weights('path/to/load/directory')
        """
        # Load the entire model
        self.load_state_dict(torch.load(os.path.join(load_dir, 'gan_model.pth')))
        
        # Optionally, load individual components
        self.encoder.load_state_dict(torch.load(os.path.join(load_dir, 'encoder.pth')))
        self.decoder.load_state_dict(torch.load(os.path.join(load_dir, 'decoder.pth')))
        
        if load_discriminator:
            self.discriminator.load_state_dict(torch.load(os.path.join(load_dir, 'discriminator.pth')))
        
        print(f"Model weights loaded from {load_dir}")

    @classmethod
    def load_for_prediction(cls, load_dir, **kwargs):
        """
        Load the model for prediction (without the discriminator).

        Example:

            prediction_model = GeneExpressionGAN.load_for_prediction('path/to/load/directory')
            predictions = prediction_model.predict(new_data)
        """
        model = cls(**kwargs)
        model.load_weights(load_dir, load_discriminator=False)
        model.eval()
        return model

    def fit(self, tile_dataset, y_train, batch_size=128, num_epochs=100, lr=0.0002, beta1=0.5, num_workers=4, split_size=64):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
    
        # Create DataLoader with pinned memory for faster data transfer
        dataloader = DataLoader(
            tile_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
        prefetcher = DataPrefetcher(dataloader, device)
    
        criterion = torch.nn.MSELoss()
        
        optimizer_G = Adam(list(self.encoder.parameters()) + list(self.decoder.parameters()), lr=lr, betas=(beta1, 0.999))
        optimizer_D = Adam(self.discriminator.parameters(), lr=lr, betas=(beta1, 0.999))
        
        scheduler_G = ReduceLROnPlateau(optimizer_G, 'min', patience=10, factor=0.5)
        scheduler_D = ReduceLROnPlateau(optimizer_D, 'min', patience=10, factor=0.5)
        
        scaler = GradScaler()
    
        num_batches = len(tile_dataset)
    
        for epoch in tqdm(range(num_epochs), total=num_epochs):
            total_d_loss = 0
            total_g_loss = 0
            
            batch = prefetcher.next()
            batch_idx = 0
            
            while batch is not None:
                images = batch['imgs'].float()
                real_gene_expressions = torch.from_numpy(y_train[batch_idx*128:(batch_idx+1)*128]).to(device).float()
                
                d_loss_sum = 0
                g_loss_sum = 0
                num_splits = (images.size(0) + split_size - 1) // split_size  # Ceiling division
    
                for i in range(0, images.size(0), split_size):
                    split_images = images[i:i+split_size]
                    split_real_gene_expressions = real_gene_expressions[i:i+split_size]
    
                    # Train Discriminator
                    optimizer_D.zero_grad(set_to_none=True)
                    
                    with autocast():
                        split_fake_gene_expressions = self(split_images)
                        d_real = self.discriminator(split_real_gene_expressions)
                        d_fake = self.discriminator(split_fake_gene_expressions.detach())
                        
                        d_loss_real = criterion(d_real, torch.ones_like(d_real))
                        d_loss_fake = criterion(d_fake, torch.zeros_like(d_fake))
                        d_loss = (d_loss_real + d_loss_fake) / 2
                    
                    scaler.scale(d_loss).backward()
                    scaler.step(optimizer_D)
                    scaler.update()
    
                    d_loss_sum += d_loss.item()
    
                    # Train Generator (Encoder + Decoder)
                    optimizer_G.zero_grad(set_to_none=True)
                    
                    with autocast():
                        split_fake_gene_expressions = self(split_images)
                        g_loss_adv = criterion(self.discriminator(split_fake_gene_expressions), torch.ones_like(d_fake))
                        g_loss_rec = criterion(split_fake_gene_expressions, split_real_gene_expressions)
                        
                        g_loss = g_loss_adv + g_loss_rec
                    
                    scaler.scale(g_loss).backward()
                    scaler.step(optimizer_G)
                    scaler.update()
    
                    g_loss_sum += g_loss.item()
    
                total_d_loss += d_loss_sum / num_splits
                total_g_loss += g_loss_sum / num_splits
    
                batch_idx += 1
                if batch_idx == num_batches:
                    break
                batch = prefetcher.next()
    
            avg_d_loss = total_d_loss / num_batches
            avg_g_loss = total_g_loss / num_batches
            
            scheduler_D.step(avg_d_loss)
            scheduler_G.step(avg_g_loss)
    
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], D Loss: {avg_d_loss:.4f}, G Loss: {avg_g_loss:.4f}")
