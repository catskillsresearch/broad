import os, json, joblib, torch
from load_adata import load_adata
from merge_dict import merge_dict
from read_assets_from_h5 import read_assets_from_h5
import pandas as pd
import numpy as np
from omegaconf import OmegaConf
from pp import pp
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from GeneExpressionGAN import GeneExpressionGAN
from compute_metrics import compute_metrics

def train_gan(config):

    train_assets= read_assets_from_h5(config.all_h5_balanced_train_embed_fn)[0]
    X_train = train_assets['embeddings']
    train_barcodes = train_assets['barcodes'].flatten().astype(str).tolist()
    y_train = load_adata(config.all_h5ad_balanced_train_fn, normalize=config.normalize).values
    test_assets = read_assets_from_h5(config.all_h5_balanced_test_embed_fn)[0]
    X_test = test_assets['embeddings']
    test_barcodes = test_assets['barcodes'].flatten().astype(str).tolist()
    y_test = load_adata(config.all_h5ad_balanced_test_fn, normalize=config.normalize).values
    
    #reg, linprobe_results, scaler = train_test_reg(X_train, X_test, y_train, y_test, random_state=config.seed, genes=genes, method=config.method, max_iter=config.epochs)
    # Set random seed for reproducibility
    torch.manual_seed(random_state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Standardize the input features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Initialize and train the MLP model
    input_dim = X_train.shape[1]
    output_dim = y_train.shape[1]
    model_name = 'resnet'
    reg = AnyDecoder(input_dim=input_dim, output_dim=output_dim, model_name=model_name)
    reg.fit(X_train_scaled, y_train, max_iter = max_iter, batch_size = 8000)
    # Make predictions on the test data
    preds_all = reg.predict(X_test_scaled)

    # Compute the evaluation metrics using the test data and predictions
    with open(config.gene_list, 'r') as f:
        genes = json.load(f)['genes'] # INPUT
    results = compute_metrics(y_test, preds_all, genes=genes)
    
    config.regression_model = f"{config.model_directory_path}/decoder.pt"
    reg.save_model(config.regression_model)
    config.scaler_model = f"{config.model_directory_path}/scaler.pkl"
    joblib.dump(scaler, config.scaler_model) # Later, for testing: scaler = joblib.load(f"{config.model_directory_path}/scaler.pkl")
    linprobe_results.update({'n_train': len(y_train), 'n_test': len(y_test)})
    with open(config.regression_results, 'w') as f:
        json.dump(linprobe_results, f, sort_keys=True, indent=4)
    keys_to_print = ["n_train", "n_test", "pearson_mean", "l2_errors_mean", "r2_scores_mean", "l2_error_q1", "l2_error_q2", "l2_error_q3"]
    filtered_summary = {
        key: round(linprobe_results[key], 4)
        for key in keys_to_print
        if key in linprobe_results
    }
    pp(OmegaConf.create(filtered_summary))

if __name__=="__main__":
    from omegaconf import OmegaConf
    config = OmegaConf.load('resources/config.yaml')
    train_regressor(config)
