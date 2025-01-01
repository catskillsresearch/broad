import os
from snakemake import snakemake
import multiprocessing
from omegaconf import OmegaConf
import pandas as pd

def infer(
    data_file_path: str,  # Path to a test dataset (in Zarr format) to perform inference on.
    model_directory_path: str  # Path to save the trained model and results
):
    print("INFER", {'data_file_path': data_file_path, 'model_directory_path': model_directory_path})
    
    # Extract the name of the dataset from the file path (without extension)
    config = OmegaConf.load('resources/config.yaml')
    config.name_data = os.path.splitext(os.path.basename(data_file_path))[0]
    num_cores = multiprocessing.cpu_count()
    dict_config = OmegaConf.to_container(config)
    snakemake(snakefile = 'broad1.smk', cores=num_cores, targets=['infer'], config=dict_config, verbose=True)
    fn = f"resources/{config.name_data}_predictions.csv"
    print("INFER reading", fn, "data_file_path", data_file_path)
    prediction = pd.read_csv(fn)
    return prediction