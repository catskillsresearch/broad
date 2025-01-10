import numpy as np
import pandas as pd
import spatialdata as sd
from load_models_from_directories import load_models_from_directories
from read_assets_from_h5 import read_assets_from_h5

def make_predictions(data_file, model_directory_path, predictions_file, embeddings_fn, sample_id):
    print("make_predictions", (data_file, model_directory_path, predictions_file, embeddings_fn, sample_id))
    sdata = sd.read_zarr(data_file)
    gene_names = list(sdata["anucleus"].var.index)
    cell_ids = list(sdata["cell_id-group"].obs.query("group == 'test' or group == 'validation'")["cell_id"])
    assets, _ = read_assets_from_h5(embeddings_fn)
    X_test = assets["embeddings"]
    models = load_models_from_directories(model_directory_path)
    predictions = []
    for split_name in models.keys():
        preds = models[split_name].predict(X_test)
        predictions.append(preds)
    predictions = np.stack(predictions)
    average_predictions = np.mean(predictions, axis=0)
    average_predictions = np.where(average_predictions < 0, 0.0, average_predictions)
    prediction = pd.DataFrame(np.round(average_predictions, 2), index=cell_ids, columns=gene_names)
    prediction = prediction.reset_index(names="cell_id")
    prediction = prediction.melt(id_vars="cell_id", var_name="gene", value_name="prediction")
    pcell_ids = prediction['cell_id']
    print("pred_ids", pcell_ids[0:10])
    print('SAVING average predictions to', predictions_file)
    prediction.to_csv(predictions_file, index=False)

if __name__=="__main__":
    from omegaconf import OmegaConf
    config = OmegaConf.load('resources/config.yaml')
    make_predictions ('data/DC1.zarr', 'resources', 'resources/DC1_predictions.csv', 'resources/processed_dataset_test/ST_data_emb/DC1.h5', 'DC1')
    quit()
    make_predictions('/home/catskills/Desktop/broad/broad1-vit-mlp-1fold-balanced/data/UC1_I.zarr', 
                     '/home/catskills/Desktop/broad/broad1-vit-mlp-1fold-balanced/resources', 
                     '/home/catskills/Desktop/broad/broad1-vit-mlp-1fold-balanced/resources/UC1_I_predictions.csv',
                     '/home/catskills/Desktop/broad/broad1-vit-mlp-1fold-balanced/resources/processed_dataset_test/ST_data_emb/UC1_I.h5',
                     'UC1_I')
