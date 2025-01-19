import os, joblib, torch
import numpy as np
import pandas as pd
import spatialdata as sd
from AnyDecoder import AnyDecoder
from read_assets_from_h5 import read_assets_from_h5

def make_predictions(data_file, model_directory_path, predictions_file, embeddings_fn, sample_id):
    print("make_predictions", (data_file, model_directory_path, predictions_file, embeddings_fn, sample_id))
    os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
    sdata = sd.read_zarr(data_file)
    gene_names = list(sdata["anucleus"].var.index)
    cell_ids = list(sdata["cell_id-group"].obs.query("group == 'test' or group == 'validation'")["cell_id"])
    print("prediction on #samples", len(cell_ids))
    assets, _ = read_assets_from_h5(embeddings_fn)
    X_test = assets["embeddings"]
    model_name = 'resnet'
    input_dim = X_test.shape[1]
    output_dim = len(gene_names)
    print("input_dim, output_dim = ", (input_dim, output_dim))
    decoder = AnyDecoder(input_dim=input_dim, output_dim=output_dim, model_name=model_name) 
    decoder.load_model(f'{model_directory_path}/decoder.pt')
    decoder.eval()
    scaler = joblib.load(f"{model_directory_path}/scaler.pkl")
    X_test_scaled = scaler.transform(X_test)

    # Define batch size
    batch_size = 31822
    
    # Calculate the number of full batches and the size of the last batch
    num_full_batches = len(X_test_scaled) // batch_size
    last_batch_size = len(X_test_scaled) % batch_size
    
    batched_predictions = []
    
    # Process full batches
    for i in range(num_full_batches):
        start_idx = i * batch_size
        end_idx = (i + 1) * batch_size
        batch = X_test_scaled[start_idx:end_idx]
        batch_prediction = decoder.predict(batch)
        batched_predictions.append(batch_prediction)
    
    # Process the last batch if it exists
    if last_batch_size > 0:
        start_idx = num_full_batches * batch_size
        batch = X_test_scaled[start_idx:]
        batch_prediction = decoder.predict(batch)
        batched_predictions.append(batch_prediction)
    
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
    make_predictions ('data/UC6_I.zarr', 'resources', 'resources/UC6_I_predictions.csv', 
                      'resources/processed_dataset_test/ST_data_emb/UC6_I.h5', 'UC6_I')
