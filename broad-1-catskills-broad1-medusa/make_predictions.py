import os, json, torch
import numpy as np
import pandas as pd
import spatialdata as sd
from GeneExpressionAutoencoder import GeneExpressionAutoencoder
from read_assets_from_h5 import read_assets_from_h5
from omegaconf import OmegaConf
from load_adata import load_adata
from tqdm.auto import tqdm
from relabel import relabel
import warnings
warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`")
from hydra import hydra

def make_predictions(config, model_directory_path, predictions_file, patches_file, sample_id, batch_size):
    diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance = hydra(config)
    diagnosis = relabel(sample_id)
    gene_cov = gene_covariance[diagnosis]
    batch_size = 1000
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed)
    model_fn = f'{model_directory_path}/{diagnosis}.pt'
    print('model_fn', model_fn)
    gan = GeneExpressionAutoencoder(gene_cov).load_weights(model_fn).to(device).eval()
    assets, _ = read_assets_from_h5(patches_file)
    X_np = assets['img']
    X = torch.from_numpy(X_np).float()
    cell_ids = [int(str(x).split('_')[-1].replace("'", '').replace('x', '').replace('b','')) for x in assets['barcode'].T[0]]
    num_full_batches = len(X) // batch_size
    last_batch_size = len(X) % batch_size
    
    batched_predictions = []

    for i in tqdm(range(num_full_batches), total=num_full_batches):
        start_idx = i * batch_size
        end_idx = (i + 1) * batch_size
        batch = X[start_idx:end_idx]
        batch_prediction = gan.predict(batch)
        batched_predictions.append(batch_prediction)
    
    if last_batch_size > 0:
        start_idx = num_full_batches * batch_size
        batch = X[start_idx:]
        batch_prediction = gan.predict(batch)
        batched_predictions.append(batch_prediction)
    
    # Gene names
    with open(config.gene_list, 'r') as f:
        gene_names = json.load(f)['genes']
        
    # Combine all batch predictions
    prediction = np.vstack(batched_predictions)
    prediction = np.maximum(prediction, 0.0)  # Replace negative values with 0
    prediction = np.round(prediction, 2)
    prediction = pd.DataFrame(prediction, index=cell_ids, columns=gene_names)
    prediction = prediction.reset_index(names="cell_id")
    prediction = prediction.melt(id_vars="cell_id", var_name="gene", value_name="prediction")
    pcell_ids = prediction['cell_id']
    print('SAVING predictions to', predictions_file)
    # Replace inf and -inf with 0
    prediction.replace([np.inf, -np.inf], 0, inplace=True)
    # Replace NaN with 0
    prediction.fillna(0, inplace=True)
    prediction.to_csv(predictions_file, index=False)

if __name__=="__main__":
    from omegaconf import OmegaConf
    config = OmegaConf.load('resources/config.yaml')
    make_predictions (config, 'resources', 'resources/UC6_I_predictions.csv', 'resources/processed_dataset_test/patches/UC6_I.h5', 'UC6_I', batch_size = config.batch_size)
