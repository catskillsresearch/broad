import os, json
from load_adata import load_adata
from types import SimpleNamespace
from merge_dict import merge_dict
from read_assets_from_h5 import read_assets_from_h5
from save_model import save_model
import pandas as pd
import numpy as np
from train_test_reg import train_test_reg

def process_split(input, output, params, config, fold):
    args = SimpleNamespace(**config)
    
    with open(input.gene_list, 'r') as f:
        genes = json.load(f)['genes'] # INPUT
    
    all_split_assets = {}
    for split_key, split_file, embed_dir in [("train", input.train_split, input.train_embeddings),
                                             ("test", input.test_split, input.test_embeddings)]:
        split_df = pd.read_csv(split_file) # INPUT
        split_assets = {}
        for i in range(len(split_df)):
            sample_id = split_df.iloc[i]['sample_id']
            embed_path = os.path.join(embed_dir, f'{sample_id}.h5')
            expr_path = os.path.join(args.dir_dataset, split_df.iloc[i]['expr_path'])
            
            assets, _ = read_assets_from_h5(embed_path)
            barcodes = assets['barcodes'].flatten().astype(str).tolist()
            adata = load_adata(expr_path, genes=genes, barcodes=barcodes, normalize=params.normalize)
            assets['adata'] = adata.values
            split_assets = merge_dict(split_assets, assets)
        
        for key, val in split_assets.items():
            split_assets[key] = np.concatenate(val, axis=0)
        all_split_assets[split_key] = split_assets
    
    X_train, y_train = all_split_assets['train']['embeddings'], all_split_assets['train']['adata']
    X_test, y_test = all_split_assets['test']['embeddings'], all_split_assets['test']['adata']
    
    reg, linprobe_results = train_test_reg(X_train, X_test, y_train, y_test, random_state=params.seed, genes=genes, method=params.method)
    
    save_model(reg, os.path.dirname(output.model), params.method)
    
    probe_summary = {'n_train': len(y_train), 'n_test': len(y_test)}
    probe_summary.update(linprobe_results)
    
    with open(output.results, 'w') as f:
        json.dump(linprobe_results, f, sort_keys=True, indent=4)
    
    with open(output.summary, 'w') as f:
        json.dump(probe_summary, f, sort_keys=True, indent=4)