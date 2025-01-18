import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from AnyEncoder import AnyEncoder
from AnyDecoder import AnyDecoder

class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

class GeneExpressionGAN(nn.Module):
    def __init__(self, encoder_weights_root, decoder_input_dim=768, decoder_output_dim=460):
        super(GeneExpressionGAN, self).__init__()
        
        self.encoder = AnyEncoder(weights_root=encoder_weights_root)
        self.decoder = AnyDecoder(input_dim=decoder_input_dim, output_dim=decoder_output_dim).model
        self.discriminator = Discriminator(decoder_output_dim)

    def forward(self, x):
        encoded_features = self.encoder(x)
        gene_expression = self.decoder(encoded_features)
        return gene_expression

    def fit(self, X_train, y_train, batch_size=32, num_epochs=100, lr=0.0002, beta1=0.5):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)

        # Create DataLoader
        dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        criterion = nn.MSELoss()
        optimizer_G = optim.Adam(list(self.encoder.parameters()) + list(self.decoder.parameters()), lr=lr, betas=(beta1, 0.999))
        optimizer_D = optim.Adam(self.discriminator.parameters(), lr=lr, betas=(beta1, 0.999))
        
        scheduler_G = ReduceLROnPlateau(optimizer_G, 'min', patience=10, factor=0.5)
        scheduler_D = ReduceLROnPlateau(optimizer_D, 'min', patience=10, factor=0.5)
        
        scaler = GradScaler()

        for epoch in tqdm(range(num_epochs), total=num_epochs):
            total_d_loss = 0
            total_g_loss = 0
            
            for images, real_gene_expressions in dataloader:
                images, real_gene_expressions = images.to(device), real_gene_expressions.to(device)
                
                # Train Discriminator
                optimizer_D.zero_grad()
                
                with autocast():
                    fake_gene_expressions = self(images)
                    d_real = self.discriminator(real_gene_expressions)
                    d_fake = self.discriminator(fake_gene_expressions.detach())
                    
                    d_loss_real = criterion(d_real, torch.ones_like(d_real))
                    d_loss_fake = criterion(d_fake, torch.zeros_like(d_fake))
                    d_loss = (d_loss_real + d_loss_fake) / 2
                
                scaler.scale(d_loss).backward()
                scaler.step(optimizer_D)

                # Train Generator (Encoder + Decoder)
                optimizer_G.zero_grad()
                
                with autocast():
                    fake_gene_expressions = self(images)
                    g_loss_adv = criterion(self.discriminator(fake_gene_expressions), torch.ones_like(d_fake))
                    g_loss_rec = criterion(fake_gene_expressions, real_gene_expressions)
                    
                    g_loss = g_loss_adv + g_loss_rec
                
                scaler.scale(g_loss).backward()
                scaler.step(optimizer_G)

                scaler.update()

                total_d_loss += d_loss.item()
                total_g_loss += g_loss.item()

            avg_d_loss = total_d_loss / len(dataloader)
            avg_g_loss = total_g_loss / len(dataloader)
            
            scheduler_D.step(avg_d_loss)
            scheduler_G.step(avg_g_loss)

            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], D Loss: {avg_d_loss:.4f}, G Loss: {avg_g_loss:.4f}")

    def predict(self, X):
        self.eval()
        device = next(self.parameters()).device
        X_tensor = torch.FloatTensor(X).to(device)
        
        with torch.no_grad():
            gene_expressions = self(X_tensor)
        
        return gene_expressions.cpu().numpy()

if 0:
    # Example usage
    encoder_weights_root = "mobilenetv2_100.ra_in1k"
    gene_expression_gan = GeneExpressionGAN(encoder_weights_root=encoder_weights_root)
    
    # Assuming X_train is an array of 1024x1 image vectors and y_train is an array of 460x1 gene expression vectors
    # X_train = ...
    # y_train = ...
    
    # Train the GAN
    gene_expression_gan.fit(X_train, y_train, batch_size=32, num_epochs=100)
    
    # Make predictions
    # X_test = ...
    predictions = gene_expression_gan.predict(X_test)
