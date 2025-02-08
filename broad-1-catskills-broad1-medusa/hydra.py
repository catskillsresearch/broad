from read_assets_from_h5 import read_assets_from_h5
from load_adata import load_adata
import numpy as np
from relabel import relabel

def hydra(config):
    diagnoses = ['UC_I', 'UC_NI', 'DC']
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
    
    return diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance