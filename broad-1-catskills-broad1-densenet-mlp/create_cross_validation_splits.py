import os
import pandas as pd
from pprint import pprint

def create_cross_validation_splits(config):
    """
    Creates cross-validation splits (leave-one-out cv) for spatial transcriptomics data by splitting
    samples into training and testing sets and saving them as CSV files.

    Example for samples ["UC1_NI", "UC1_I", "UC6_NI"]:
      FOLD 0: TRAIN: ["UC1_NI", "UC1_I"] TEST: ["UC6_NI"]
      FOLD 1: TRAIN: ["UC1_NI", "UC6_NI"] TEST: ["UC1_I"]
      FOLD 2: TRAIN: ["UC6_NI", "UC1_I"] TEST: ["UC1_NI"]

    Parameters:
    -----------
    config['dir_dataset'] : str
        Path to the directory where processed datasets are saved.
    config['n_fold'] : int, optional
        Number of folds for cross-validation (leave-one-out cv). If None, defaults to number of ST files.
    """
    # List all files in the patches directory (these represent individual samples)
    patch_files = os.listdir(config['patch_save_dir'])
    # Prepare a list to store information about the samples (patches and gene expression data path)
    all_ST = []
    # Extra paths by iterating over patch files
    for patch_file in patch_files:
        if patch_file.endswith('.h5'):
            # Extract sample ID from patch file name
            sample_id = patch_file.split('.')[0]
            # Corresponding gene expression data file (should be in 'adata' directory)
            expr_file = os.path.join("adata", f"{sample_id}.h5ad")
            all_ST.append({
                "sample_id": sample_id,
                "patches_path": os.path.join("patches", patch_file),
                "expr_path": expr_file
            })

    df_all_ST = pd.DataFrame(all_ST)

    # If config['n_fold'] is not specified, default to using the number of available samples
    if config['n_fold'] is None:
        config['n_fold'] = len(df_all_ST)
    # Ensure that the number of folds does not exceed the number of available samples
    config['n_fold'] = min(config['n_fold'], len(df_all_ST))

    print("\n -- CREATE CROSS-VALIDATION SPLITS --------------------------------------------\n")

    # Generate cross-validation splits (leave-one-out CV)
    for i in range(config['n_fold']):
        # Select the current sample as the test set (leave-one-out)
        test_df = df_all_ST.iloc[[i]]
        # Use the remaining samples as the training set
        train_df = df_all_ST.drop(i)

        print(f"Index {i}:")
        print("Train DataFrame:")
        print(train_df)
        print("Test DataFrame:")
        print(test_df)

        # Save the train and test DataFrames as CSV files in the splits directory
        train_filename = f"train_{i}.csv"
        test_filename = f"test_{i}.csv"
        train_df.to_csv(os.path.join(config['splits_save_dir'], train_filename), index=False)
        test_df.to_csv(os.path.join(config['splits_save_dir'], test_filename), index=False)
        print(f"Saved {train_filename} and {test_filename}")
