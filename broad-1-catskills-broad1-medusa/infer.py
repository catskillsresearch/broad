import os, luigi
from Inference import Inference
from CreateConfigFile import CreateConfigFile
import pandas as pd

def infer(
    data_file_path: str,  # Path to a test dataset (in Zarr format) to perform inference on.
    model_directory_path: str):  # Path to save the trained model and results
    cmd = f'python Inference.py {data_file_path} {model_directory_path}'
    os.system(cmd)
    name_data = os.path.splitext(os.path.basename(data_file_path))[0]
    predictions_fn = f'{model_directory_path}/{name_data}_predictions.csv'
    prediction = pd.read_csv(predictions_fn)
    print("RETURNING PREDICTION FOR", name_data, len(prediction))
    return prediction

if __name__=="__main__":
    cwd = os.getcwd()
    infer(f'{cwd}/data/UC6_I.zarr', f'{cwd}/resources')
