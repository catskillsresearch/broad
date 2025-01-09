import os, json
from load_adata import load_adata
from merge_dict import merge_dict
from read_assets_from_h5 import read_assets_from_h5
from save_model import save_model
import pandas as pd
import numpy as np
from train_test_reg import train_test_reg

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
    reg, linprobe_results = train_test_reg(X_train, X_test, y_train, y_test, random_state=config.seed, genes=genes, method=config.method)
    config.regression_model = f"{config.model_directory_path}/model_{config.method}.pkl"
    save_model(reg, config.model_directory_path, config.method)
    linprobe_results.update({'n_train': len(y_train), 'n_test': len(y_test)})
    with open(config.regression_results, 'w') as f:
        json.dump(linprobe_results, f, sort_keys=True, indent=4)

if __name__=="__main__":
    from omegaconf import OmegaConf
    config = OmegaConf.load('resources/config.yaml')
    train_regressor(config)
