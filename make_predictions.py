import numpy as np
import pandas as pd
from types import SimpleNamespace
import spatialdata as sd
from load_models_from_directories import load_models_from_directories
from read_assets_from_h5 import read_assets_from_h5

def make_predictions(input, output, config):
    name_data = config['name_data']
    data_file = f"data/{name_data}.zarr"
    sdata = sd.read_zarr(data_file)
    gene_names = list(sdata["anucleus"].var.index)
    
    assets, _ = read_assets_from_h5(input.embeddings[0])
    cell_ids = assets['barcodes'].flatten().astype(str).tolist()
    
    X_test = assets["embeddings"]
    models = load_models_from_directories(config["results_dir"])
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
    pfn = output.predictions[0]
    print('SAVING average predictions to', pfn)
    prediction.to_csv(pfn, index=False)