from config_yaml_mk import config_yaml_mk
import os

def train(
    data_directory_path: str, # Path to the input data directory
    model_directory_path: str # Path to save the trained model and results
):
    config = config_yaml_mk (data_directory_path, model_directory_path) 
    # only train locally because CrunchDAO doesn't allow .snakemake creation
    if os.uname().nodename == 'catskills-Z390-AORUS-MASTER':
        from snakemake import snakemake
        import multiprocessing
        num_cores = multiprocessing.cpu_count()
        snakemake(snakefile = 'broad1.smk', cores=num_cores, targets=['train'])
    else:
        return
