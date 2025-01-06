import os
from omegaconf import OmegaConf
from parallel_run import parallel_run
from preprocess_spatial_transcriptomics import preprocess_spatial_transcriptomics

def rule_preprocess_spatial_transcriptomics(config): #  PARALLEL 1:1
    jobs = []
    for name_data in config.list_ST_name_data:
        conf = OmegaConf.create(config)
        conf.zarr_file = f"data/{name_data}.zarr"
        conf.viz_file = f'{conf.dir_dataset}/patches/{name_data}_viz.png' if conf.show_extracted_images else None
        conf.adata_dir = f'{conf.dir_dataset}/adata'
        conf.patches_dir = f'{conf.dir_dataset}/patches'
        conf.name_data = name_data
        # outputs
        conf.adata_file = f'{conf.dir_dataset}/adata/{name_data}.h5ad'
        conf.patches_file = f'{conf.dir_dataset}/patches/{name_data}.h5'
        if not(os.path.exists(conf.adata_file) and os.path.exists(conf.patches_file)):
            jobs.append(conf)
    parallel_run(preprocess_spatial_transcriptomics, jobs)
