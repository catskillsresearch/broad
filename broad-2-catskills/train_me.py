import torch
import warnings
warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`")
from GeneExpressionAutoencoder import GeneExpressionAutoencoder
from glob import glob

def train_me(config, X, y, genecov, diagnosis='UC_NI', batch_size=2000, lr=9.8e-4, num_epochs=10):
    print('diagnosis', diagnosis)
    print('batch_size', batch_size)
    print('num_epochs', num_epochs)
    print('lr', lr)
    try:
        model = list(sorted(glob(f'resources/decoder_*{diagnosis}_*.pt')))[-1]
        loss = model.split('_')[-1].replace('.pt','')
        epoch = f'{diagnosis}_{loss}'
        print('rho', loss)
    except:
        epoch = diagnosis
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_fn = f'resources/{diagnosis}_0.294351.pt'
    gan = GeneExpressionAutoencoder(genecov)
    try:
        gan.load_weights(model_fn).to(device).eval()
    except:
        pass
        
    gan.fit(X, y, batch_size=batch_size, num_epochs=num_epochs, flavor=diagnosis)

if __name__ == "__main__":
    from omegaconf import OmegaConf
    from hydra import hydra
    config = OmegaConf.load('resources/config.yaml')
    diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance = hydra(config)
    for diagnosis in diagnoses[2:]:
        mask = diagnosis_mask[diagnosis]
        X, y, genecov = X_train_diagnosis[diagnosis], y_train_diagnosis[diagnosis], gene_covariance[diagnosis]
        train_me(config, X, y, genecov, diagnosis, num_epochs=10, batch_size=91)


