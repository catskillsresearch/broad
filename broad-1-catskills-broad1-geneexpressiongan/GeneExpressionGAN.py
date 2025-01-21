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

    def fit(self, tile_dataset, y_train, batch_size=128, num_epochs=100, lr=0.0002, beta1=0.5, num_workers=4, encoder_unfreeze_epoch=50):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)

        # Initially freeze the encoder
        self.set_encoder_trainable(False)

        # Create DataLoader
        dataloader = DataLoader(
            tile_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=post_collate_fn
        )

        criterion = nn.MSELoss()
        
        # Separate optimizers for encoder and decoder
        optimizer_E = optim.Adam(self.encoder.parameters(), lr=lr/10, betas=(beta1, 0.999))
        optimizer_D = optim.Adam(self.decoder.parameters(), lr=lr, betas=(beta1, 0.999))
        optimizer_Disc = optim.Adam(self.discriminator.parameters(), lr=lr, betas=(beta1, 0.999))
        
        scheduler_E = ReduceLROnPlateau(optimizer_E, 'min', patience=10, factor=0.5)
        scheduler_D = ReduceLROnPlateau(optimizer_D, 'min', patience=10, factor=0.5)
        scheduler_Disc = ReduceLROnPlateau(optimizer_Disc, 'min', patience=10, factor=0.5)
        
        scaler = GradScaler()

        num_batches = len(tile_dataset)

        for epoch in tqdm(range(num_epochs), total=num_epochs):
            total_d_loss = 0
            total_g_loss = 0
            
            # Unfreeze encoder after specified epoch
            if epoch == encoder_unfreeze_epoch:
                self.set_encoder_trainable(True)
                print("Unfreezing encoder")
            
            for batch_idx, batch in enumerate(dataloader):
                batch = post_collate_fn(batch)
                images = batch['imgs'].to(device).float()
                real_gene_expressions = torch.from_numpy(y_train[batch_idx*128:(batch_idx+1)*128]).to(device).float()
                
                # Train Discriminator
                optimizer_Disc.zero_grad()
                
                with torch.autocast(device_type='cuda', dtype=self.encoder.precision):
                    fake_gene_expressions = self(images)
                    d_real = self.discriminator(real_gene_expressions)
                    d_fake = self.discriminator(fake_gene_expressions.detach())
                    
                    d_loss_real = criterion(d_real, torch.ones_like(d_real))
                    d_loss_fake = criterion(d_fake, torch.zeros_like(d_fake))
                    d_loss = (d_loss_real + d_loss_fake) / 2
                
                scaler.scale(d_loss).backward()
                scaler.step(optimizer_Disc)

                # Train Generator (Encoder + Decoder)
                optimizer_E.zero_grad()
                optimizer_D.zero_grad()
                
                with torch.autocast(device_type='cuda', dtype=self.encoder.precision):
                    fake_gene_expressions = self(images)
                    g_loss_adv = criterion(self.discriminator(fake_gene_expressions), torch.ones_like(d_fake))
                    g_loss_rec = criterion(fake_gene_expressions, real_gene_expressions)
                    
                    g_loss = g_loss_adv + g_loss_rec
                
                scaler.scale(g_loss).backward()
                scaler.step(optimizer_E)
                scaler.step(optimizer_D)

                scaler.update()

                total_d_loss += d_loss.item()
                total_g_loss += g_loss.item()

                if batch_idx == num_batches - 1:  # Last batch
                    break

            avg_d_loss = total_d_loss / num_batches
            avg_g_loss = total_g_loss / num_batches
            
            scheduler_Disc.step(avg_d_loss)
            scheduler_E.step(avg_g_loss)
            scheduler_D.step(avg_g_loss)

            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], D Loss: {avg_d_loss:.4f}, G Loss: {avg_g_loss:.4f}")

    def predict(self, X):
        self.eval()
        device = next(self.parameters()).device
        X_tensor = torch.FloatTensor(X).to(device)
        
        with torch.no_grad():
            gene_expressions = self(X_tensor)
        
        return gene_expressions.cpu().numpy()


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