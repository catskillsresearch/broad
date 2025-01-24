import os, json, torch
import numpy as np
import pandas as pd
import spatialdata as sd
from GeneExpressionAutoencoder import GeneExpressionAutoencoder
from read_assets_from_h5 import read_assets_from_h5
from omegaconf import OmegaConf
from load_adata import load_adata
from tqdm.auto import tqdm

def make_predictions(config, model_directory_path, predictions_file, patches_file, sample_id):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed);
    gan = GeneExpressionAutoencoder.load_for_prediction(model_directory_path).to(device)   
    assets, _ = read_assets_from_h5(patches_file)
    X = assets['img']
    cell_ids = [int(str(x).split('_')[-1].replace("'", '').replace('x', '').replace('b','')) for x in assets['barcode'].T[0]]

    batched_predictions = [gan.predict(X, batch_size = config.batch_size)]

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
    prediction.to_csv(predictions_file, index=False)


if __name__=="__main__":
    from omegaconf import OmegaConf
    config = OmegaConf.load('resources/config.yaml')
    make_predictions (config, 'resources', 'resources/UC6_I_predictions.csv', 
                      'resources/processed_dataset_test/ST_data_emb/UC6_I.h5', 'UC6_I')
