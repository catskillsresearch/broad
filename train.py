from config_yaml_mk import config_yaml_mk
from snakemake import snakemake

def train(
    data_directory_path: str, # Path to the input data directory
    model_directory_path: str # Path to save the trained model and results
):
    config = config_yaml_mk (data_directory_path, model_directory_path) 
    snakemake(snakefile = 'broad1.smk', cores="all")