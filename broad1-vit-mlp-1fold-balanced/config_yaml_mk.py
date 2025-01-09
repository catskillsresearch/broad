import os
from omegaconf import OmegaConf

def config_yaml_mk(
    data_directory_path: str,  # Path to the input data directory
    model_directory_path: str  # Path to save the trained model and results
):
    config_path = os.path.join(model_directory_path, "config.yaml")

    if os.path.exists(config_path):
        OmegaConf.load(config_path)
        
    # Encoder selection
    #encoder_name = "densenet121.tv_in1k"
    #encoder_weights_name = encoder_name

    # Encoder selection
    encoder_name = "vit_base_patch16_224.augreg2_in21k_ft_in1k"
    encoder_weights_name = encoder_name
    
    weights_root_fn = os.path.join(model_directory_path, f"{encoder_weights_name}.pytorch_model.bin")
    
    # Directory to store the processed train dataset 
    dir_processed_dataset = os.path.join(model_directory_path, "processed_dataset")

    # Directory to store models and results
    dir_models_and_results = os.path.join(model_directory_path, "ST_pred_results")

    """
    list_ST_name_data: list
        List of spatial transcriptomics data names.
    data_directory_path: str
        Path to the directory containing the input data in `.zarr` format.
    dir_processed_dataset: str
        Path to the directory where processed datasets and outputs will be saved.
    size_subset: int, optional
        ST data sample size. If None, no sampling.
    target_patch_size: int, optional
        Target size of image patches to extract.
    vis_width: int, optional
        Width of the visualization output for spatial and image patches.
    show_extracted_images: bool
    """

    from glob import glob
    fns = glob('data/*.zarr')
    st_names = [x.split('/')[1].split('.')[0] for x in fns if 'DC1' not in x]
    
    # Training parameters
    args_dict = {
        'data_directory_path': data_directory_path,
        'model_directory_path': model_directory_path,     
        "encoder": encoder_name,
        "encoder_weights": encoder_weights_name,
        "method": "mlp",
        "data_directory_path": data_directory_path,
        "size_subset": 10000,
        "target_patch_size": 32,
        "show_extracted_images": False,
        "vis_width": 1000,
        "seed": 1,
        "overwrite": True,
        "dir_dataset": dir_processed_dataset,
        "embed_dataroot": os.path.join(dir_processed_dataset, "ST_data_emb"),
        "results_dir": dir_models_and_results,
        "n_fold": 2,
        "batch_size": 128,
        "epochs": 100,
        "num_workers": 0,
        "alpha": None,
        "normalize": False,
        "weights_root": weights_root_fn,
        "list_ST_name_data": st_names,
        "name_data": 'unspecified',
        "patch_save_dir": os.path.join(dir_processed_dataset, "patches"),
        "adata_save_dir": os.path.join(dir_processed_dataset, "adata"),
        "splits_save_dir": os.path.join(dir_processed_dataset, "splits")
    }
    for key in args_dict:
        if key.endswith('_dir'):
            fn = args_dict[key]
            if not os.path.exists(fn):
                os.makedirs(fn, exist_ok = True)
                print('created', fn)
                
    config = OmegaConf.create(args_dict)
    config.patch_files = [os.path.join(config.dir_dataset, "patches", f"{name_data}.h5") for name_data in config.list_ST_name_data]
    config.adata_files = [os.path.join(config.dir_dataset, "adata", f"{name_data}.h5ad") for name_data in config.list_ST_name_data]

    config.split_results = []
    for fold in range(config.n_fold):
        fold_dir = f"{config.results_dir}/split{fold}"
        os.makedirs(fold_dir, exist_ok=True)
        config.split_results.append(f'{fold_dir}/results.json')

    config.kfold_results = os.path.join(config.results_dir, "results_kfold.json")
    config.dataset_results = os.path.join(config.results_dir, "dataset_results.json")

    config.all_h5ad_fn = f'{config.model_directory_path}/all.h5ad'
    config.all_h5_fn = f'{config.model_directory_path}/all.h5'
    config.all_h5ad_balanced_train_fn = f'{config.model_directory_path}/all_balanced_train.h5ad'
    config.all_h5_balanced_train_fn = f'{config.model_directory_path}/all_balanced_train.h5'
    config.all_h5ad_balanced_test_fn = f'{config.model_directory_path}/all_balanced_test.h5ad'
    config.all_h5_balanced_test_fn = f'{config.model_directory_path}/all_balanced_test.h5'
    config.all_h5_balanced_train_embed_fn = f'{config.model_directory_path}/all_balanced_train_embed.h5'
    config.all_h5_balanced_test_embed_fn = f'{config.model_directory_path}/all_balanced_test_embed.h5'
    config.gene_list = f"{config.dir_dataset}/var_genes.json"
    config.regression_model = f"{config.model_directory_path}/model_{config.method}.pkl"
    config.regression_results = f"{config.model_directory_path}/results_regressor.json"
    
    OmegaConf.save(config=config, f=config_path)
    return config

if __name__=="__main__":
    config_yaml_mk('/home/catskills/Desktop/broad/broad1-vit-mlp-1fold-balanced/data', '/home/catskills/Desktop/broad/broad1-vit-mlp-1fold-balanced/resources')
