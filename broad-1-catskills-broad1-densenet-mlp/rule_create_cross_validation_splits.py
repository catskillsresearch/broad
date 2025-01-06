import os
from create_cross_validation_splits import create_cross_validation_splits

def rule_create_cross_validation_splits(config):
    # rule_create_cross_validation_splits - MANY:MANY (parallelism inside procedure)
    config.patch_files = [os.path.join(config.dir_dataset, "patches", f"{name_data}.h5") for name_data in config.list_ST_name_data]
    config.adata_files = [os.path.join(config.dir_dataset, "adata", f"{name_data}.h5ad") for name_data in config.list_ST_name_data]
    # outputs
    train = [os.path.join(config.splits_save_dir, f"train_{fold}.csv") for fold in range(config.n_fold)]
    test = [os.path.join(config.splits_save_dir, f"test_{fold}.csv") for fold in range(config.n_fold)]
    for fn in train + test + config.patch_files + config.adata_files:
        if not os.path.exists(fn):
            create_cross_validation_splits(config)
            return

if __name__=="__main__":
    from config_yaml_mk import config_yaml_mk
    data_directory_path = 'data'
    model_directory_path = 'resources'
    config = config_yaml_mk (data_directory_path, model_directory_path) 
    rule_create_cross_validation_splits(config)
