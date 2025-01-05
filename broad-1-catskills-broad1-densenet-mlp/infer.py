import os
from omegaconf import OmegaConf

def infer(
    data_file_path: str,  # Path to a test dataset (in Zarr format) to perform inference on.
    model_directory_path: str  # Path to save the trained model and results
):
    print("INFER", {'data_file_path': data_file_path, 'model_directory_path': model_directory_path})
    # Extract the name of the dataset from the file path (without extension)
    config = OmegaConf.load(model_directory_path + '/config.yaml')
    config.name_data = os.path.splitext(os.path.basename(data_file_path))[0]
    if 0:  # Snakemake breaks on CrunchDAO
        import multiprocessing
        from snakemake import snakemake
        num_cores = multiprocessing.cpu_count()
        dict_config = OmegaConf.to_container(config)
        snakemake(snakefile = 'broad1.smk', cores=num_cores,
                  targets=['infer'], config=dict_config, verbose=True)
        fn = model_directory_path + f"/{config.name_data}_predictions.csv"
    else:
        # rule preprocess_data:
        patch_save_dir = model_directory_path + "/processed_dataset_test/patches"
        output = OmegaConf.create({'patches': model_directory_path + "/processed_dataset_test/patches/{name_data}.h5".format(name_data=config["name_data"])})
        if True or not os.path.exists(output.patches):
            os.makedirs(patch_save_dir, exist_ok=True)
            from preprocess_data import preprocess_data
            preprocess_data(data_file_path, patch_save_dir, config)

        # rule generate_embeddings_eval:
        input = OmegaConf.create({'patches': model_directory_path + "/processed_dataset_test/patches/{name_data}.h5".format(name_data=config["name_data"]),
                                  'weights_file': config["weights_root"]})
        params = OmegaConf.create({'output_dir': model_directory_path + "/processed_dataset_test/ST_data_emb"})
        output = OmegaConf.create({'embeddings': model_directory_path + "/processed_dataset_test/ST_data_emb/{name_data}.h5".format(name_data=config["name_data"])})
        if True or not os.path.exists(output.embeddings):
            os.makedirs(params.output_dir, exist_ok=True)
            from generate_embeddings_eval import generate_embeddings_eval
            generate_embeddings_eval(input, output, config)

        # rule infer:
        predictions_fn = f'{model_directory_path}/{config.name_data}_predictions.csv'
        embeddings_fn = f'{model_directory_path}/processed_dataset_test/ST_data_emb/{config.name_data}.h5'
        print("predictions_fn", predictions_fn)
        if True or not os.path.exists(predictions_fn):
            from make_predictions import make_predictions
            make_predictions(data_file_path, model_directory_path, predictions_fn, embeddings_fn, config.name_data)

    print("INFER reading", predictions_fn)
    import pandas as pd
    prediction = pd.read_csv(predictions_fn)
    return prediction

if __name__=="__main__":
    infer('data/UC1_I.zarr', 'resources')
