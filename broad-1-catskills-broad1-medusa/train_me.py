from omegaconf import OmegaConf
import torch
from GeneExpressionAutoencoder import GeneExpressionAutoencoder
from read_assets_from_h5 import read_assets_from_h5
from load_adata import load_adata
import warnings
import numpy as np
from relabel import relabel
from glob import glob
warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`")

def hydra(config):
    assets, _ = read_assets_from_h5(config.all_h5_balanced_train_fn)
    X_train = assets['img']
    y_train = load_adata(config.all_h5ad_balanced_train_fn, normalize=config.normalize).values
    labels = assets['barcode'][:,0]
    labels = np.vectorize(lambda x: x.decode('utf-8').split('_x')[0])(labels)
    labels = np.vectorize(relabel)(labels)
    diagnosis_mask = {label: labels == label for label in diagnoses}
    
    # Input validation
    assert not np.isnan(X_train).any(), "NaN values found in training images"
    assert not np.isinf(y_train).any(), "Inf values found in training labels"
    
    X_train_diagnosis = {diagnosis: X_train[mask] for diagnosis, mask in diagnosis_mask.items()}
    y_train_diagnosis = {diagnosis: y_train[mask] for diagnosis, mask in diagnosis_mask.items()}
    
    print("start genecov")
    gene_covariance = {}
    for diagnosis, mask in diagnosis_mask.items():
        cov = np.cov(y_train[mask], rowvar=False)
        # Normalize covariance matrix
        cov = (cov - np.mean(cov)) / (np.std(cov) + 1e-8)
        gene_covariance[diagnosis] = cov
    print("end genecov")
    
    return diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance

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
    gan = GeneExpressionAutoencoder() # .load_for_prediction(config.model_directory_path, epoch=epoch).to(device)   
    gan.fit(X, y, genecov, batch_size=batch_size, num_epochs=num_epochs, lr=lr, flavor=diagnosis)

if __name__ == "__main__":
    config = OmegaConf.load('resources/config.yaml')
    diagnoses = ['UC_I', 'UC_NI', 'DC']
    diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance = hydra(config)
    
    for idx in range(5):  # 10):
        for diagnosis in diagnoses:
            mask = diagnosis_mask[diagnosis]
            X, y, genecov = X_train_diagnosis[diagnosis], y_train_diagnosis[diagnosis], gene_covariance[diagnosis]
            train_me(config, X, y, genecov, diagnosis, num_epochs=10, lr=1e-4, batch_size=2100)
