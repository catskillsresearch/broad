import os
import pandas as pd
from combine_hdf5_files import combine_hdf5_files
from combine_h5ad_files import combine_h5ad_files

def combine_h5_files(config):
    """
    Creates train/test for spatial transcriptomics data by
    1. Split samples into DC, UC_I and UC_NI
    2. Balance the cases
    3. Randomize the cases
    3. Split each case by train/test percentage
    4. Combine the train splits and the test splits
    5. Save to csv for fold 0

    Parameters:
    -----------
    config['dir_dataset'] : str
        Path to the directory where processed datasets are saved.
    """
    # Prepare a list to store information about the samples (patches and gene expression data path)
    all_ST = []
    # Extra paths by iterating over patch files
    for patch_file in config.patch_files:
        if patch_file.endswith('.h5'):
            # Extract sample ID from patch file name
            sample_id = patch_file.split('.')[0].split('/')[-1]
            # Corresponding gene expression data file (should be in 'adata' directory)
            expr_file = f"{config.adata_save_dir}/{sample_id}.h5ad"
            all_ST.append({
                "sample_id": sample_id,
                "patches_path": patch_file,
                "expr_path": expr_file
            })
    df_all_ST = pd.DataFrame(all_ST)
    pd.set_option('display.max_colwidth', None)
    print(df_all_ST)
    combine_h5ad_files(df_all_ST.expr_path.values, config.all_h5ad_fn)
    combine_hdf5_files(df_all_ST.patches_path.values, config.all_h5_fn)

if __name__=="__main__":
    from omegaconf import OmegaConf
    config = OmegaConf.load('resources/config.yaml')
    combine_h5_files(config)
