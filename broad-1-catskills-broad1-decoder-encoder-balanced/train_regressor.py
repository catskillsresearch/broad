import os, json, joblib
from load_adata import load_adata
from merge_dict import merge_dict
from read_assets_from_h5 import read_assets_from_h5
from save_model import save_model
import pandas as pd
import numpy as np
from train_test_reg import train_test_reg
from omegaconf import OmegaConf
from pp import pp

def train_regressor(config):
    with open(config.gene_list, 'r') as f:
        genes = json.load(f)['genes'] # INPUT
    train_assets= read_assets_from_h5(config.all_h5_balanced_train_embed_fn)[0]
    X_train = train_assets['embeddings']
    train_barcodes = train_assets['barcodes'].flatten().astype(str).tolist()
    y_train = load_adata(config.all_h5ad_balanced_train_fn, normalize=config.normalize).values
    test_assets = read_assets_from_h5(config.all_h5_balanced_test_embed_fn)[0]
    X_test = test_assets['embeddings']
    test_barcodes = test_assets['barcodes'].flatten().astype(str).tolist()
    y_test = load_adata(config.all_h5ad_balanced_test_fn, normalize=config.normalize).values
    reg, linprobe_results, scaler = train_test_reg(X_train, X_test, y_train, y_test, random_state=config.seed, genes=genes, method=config.method, max_iter=config.epochs)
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
