import numpy as np
import torch, math, gc, os
from AnyEncoder import AnyEncoder
from Discriminator import Discriminator
from ResNetDecoder import ResNetDecoder
from tqdm.auto import tqdm

class GeneExpressionGAN(torch.nn.Module):

    def fit_amp_epoch_batch_train_discriminator(self, yhat_batch, y_batch):
        self.optimizer_D.zero_grad(set_to_none=True)
        d_real = self.discriminator(y_batch)
        d_fake = self.discriminator(yhat_batch.detach())
        d_loss_real = self.bce_criterion(d_real, torch.ones_like(d_real))
        d_loss_fake = self.bce_criterion(d_fake, torch.zeros_like(d_fake))
        d_loss = (d_loss_real + d_loss_fake) / 2
        self.grad_scaler.scale(d_loss).backward()
        self.grad_scaler.step(self.optimizer_D)
        self.grad_scaler.update()
        return d_loss.item()
    
    def fit_amp_epoch_batch_train_generator(self, yhat_batch, y_batch):
        self.optimizer_G.zero_grad(set_to_none=True)
        crito = self.discriminator(yhat_batch)
        g_loss_adv = self.bce_criterion(crito, torch.ones_like(crito))
        g_loss_rec = self.mse_criterion(yhat_batch, y_batch)
        g_loss = g_loss_adv + g_loss_rec   
        self.grad_scaler.scale(g_loss).backward()
        self.grad_scaler.step(self.optimizer_G)
        self.grad_scaler.update()
        return g_loss.item()
        
    def fit_amp_epoch_batch(self, X_train, y_train, batch_size, batch_idx):
        d_loss_sum = 0
        g_loss_sum = 0

        i_from = batch_idx*batch_size
        i_to = (batch_idx+1)*batch_size
        X_batch = torch.func.vmap(self.encoder.eval_transforms)(torch.from_numpy(X_train[i_from:i_to]).to(self.device, dtype=torch.float32))
        y_batch = torch.from_numpy(y_train[i_from:i_to]).to(self.device, dtype=torch.float32)

        yhat_batch = self(X_batch)
        d_loss_sum += self.fit_amp_epoch_batch_train_discriminator(yhat_batch, y_batch)
        g_loss_sum += self.fit_amp_epoch_batch_train_generator(yhat_batch, y_batch)

        # Free up device memory
        if 0:
            del X_batch, y_batch
            gc.collect()
            torch.cuda.empty_cache()

        return d_loss_sum, g_loss_sum

    def fit_amp_epoch(self, X_train, y_train, batch_size, num_epochs, epoch):
        total_d_loss = 0
        total_g_loss = 0
        for batch_idx in tqdm(range(self.num_batches), total=self.num_batches):
            d_loss_sum, g_loss_sum = self.fit_amp_epoch_batch( X_train, y_train, batch_size, batch_idx)
            total_d_loss += d_loss_sum
            total_g_loss += g_loss_sum
        avg_d_loss = total_d_loss / X_train.shape[0]
        avg_g_loss = total_g_loss / X_train.shape[0]
        self.scheduler_D.step(avg_d_loss)
        self.scheduler_G.step(avg_g_loss)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], D Loss: {avg_d_loss:.6f}, G Loss: {avg_g_loss:.6f}")
                
    def fit_amp(self, X_train, y_train, batch_size, num_epochs, lr, beta1):
        self.bce_criterion = torch.nn.BCEWithLogitsLoss()
        self.mse_criterion = torch.nn.MSELoss()
        self.optimizer_G = torch.optim.Adam(list(self.encoder.parameters()) + list(self.decoder.parameters()), lr=lr, betas=(beta1, 0.999))
        self.optimizer_D = torch.optim.Adam(self.discriminator.parameters(), lr=lr, betas=(beta1, 0.999))
        self.scheduler_G = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer_G, 'min', patience=10, factor=0.5)
        self.scheduler_D = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer_D, 'min', patience=10, factor=0.5)
        self.grad_scaler = torch.amp.GradScaler(self.device.type)
        self.num_batches = math.ceil(len(X_train)/batch_size)
        for epoch in tqdm(range(num_epochs), total=num_epochs, desc='epoch'):
            self.fit_amp_epoch(X_train, y_train, batch_size, num_epochs, epoch)

    def fit(self, X_train, y_train, batch_size=128, num_epochs=100, lr=0.0002, beta1=0.5):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
        with torch.amp.autocast('cuda', dtype=self.encoder.precision):
            self.fit_amp(X_train, y_train, batch_size, num_epochs, lr, beta1)

    def predict(self, X_train, batch_size=128):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.eval()  # Set the model to evaluation mode
        self.to(self.device)
        y_pred = []
        with torch.no_grad():  # Disable gradient computation
            for i in range(0, len(X_train), batch_size):
                X_batch = X_train[i:i+batch_size]
                X_batch_tensor = torch.func.vmap(self.encoder.eval_transforms)(torch.from_numpy(X_batch).to(self.device, dtype=torch.float32))
                
                with torch.amp.autocast('cuda', dtype=self.encoder.precision):
                    yhat_batch = self(X_batch_tensor)
                
                y_pred.append(yhat_batch.cpu().numpy())
        
        self.train()  # Set the model back to training mode
        return np.concatenate(y_pred, axis=0)
    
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
        torch.save(self.state_dict(), os.path.join(save_dir, 'gan_model.pt'))
        
        # Save individual components
        torch.save(self.encoder.state_dict(), os.path.join(save_dir, 'encoder.pt'))
        torch.save(self.decoder.state_dict(), os.path.join(save_dir, 'decoder.pt'))
        torch.save(self.discriminator.state_dict(), os.path.join(save_dir, 'discriminator.pt'))
        
        print(f"Model weights saved in {save_dir}")

    def load_weights(self, load_dir, load_discriminator=True):
        """
        Load the weights of the entire GAN model and its subcomponents.

        Example:
        
            gan_model.load_weights('path/to/load/directory')
        """
        # Load the entire model
        self.load_state_dict(torch.load(os.path.join(load_dir, 'gan_model.pt'), weights_only=True))
        
        # Optionally, load individual components
        self.encoder.load_state_dict(torch.load(os.path.join(load_dir, 'encoder.pt'), weights_only=True))
        self.decoder.load_state_dict(torch.load(os.path.join(load_dir, 'decoder.pt'), weights_only=True))
        
        if load_discriminator:
            self.discriminator.load_state_dict(torch.load(os.path.join(load_dir, 'discriminator.pt'), weights_only=True))
        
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

