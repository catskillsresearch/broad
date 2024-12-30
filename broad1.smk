# Snakefile
import os
from preprocess_spatial_transcriptomics import preprocess_spatial_transcriptomics
from generate_embeddings import generate_embeddings
from genes_json_mk import genes_json_mk
from create_cross_validation_splits import create_cross_validation_splits
from process_split import process_split
from merge_results import merge_results

configfile: "resources/config.yaml"

# Get the list of ST data names from the config
ST_DATA_NAMES = config["list_ST_name_data"]

def get_all_outputs():
    method = config["method"]
    outputs = [
        config["weights_root"],
        expand(os.path.join(config["dir_dataset"], "var_genes.json")),
        expand(os.path.join(config["dir_dataset"], "adata", "{name_data}.h5ad"), name_data=ST_DATA_NAMES),
        expand(os.path.join(config["dir_dataset"], "patches", "{name_data}.h5"), name_data=ST_DATA_NAMES),
        expand(os.path.join(config["splits_save_dir"], "train_{fold}.csv"), fold=range(config["n_fold"])),
        expand(os.path.join(config["splits_save_dir"], "test_{fold}.csv"), fold=range(config["n_fold"])),
        os.path.join(config["results_dir"], "results_kfold.json"),
        os.path.join(config["results_dir"], "dataset_results.json"),
        expand(os.path.join(config["results_dir"], "split{fold}", "results.json"), fold=range(config["n_fold"])),
        expand(os.path.join(config["results_dir"], "split{fold}", "summary.json"), fold=range(config["n_fold"])),
        expand(os.path.join(config["results_dir"], "split{fold}",  f'model_{method}.pkl'), fold=range(config["n_fold"]))
    ]
    if config["show_extracted_images"]:
        outputs.append(expand(os.path.join(config["dir_dataset"], "patches", "{name_data}_viz.png"), name_data=ST_DATA_NAMES))
    return outputs

rule all:
    input:
        get_all_outputs()

rule copy_weights:
    input:
        config["weights_src"]
    output:
        config["weights_root"]
    shell:
        "cp {input} {output}"

rule create_directories:
    output:
        directory(config["dir_dataset"]),
        directory(config["embed_dataroot"]),
        directory(config["results_dir"]),
        directory(config["splits_save_dir"])
    run:
        for dir in output:
            os.makedirs(dir, exist_ok=True)

rule preprocess_spatial_transcriptomics:
    input:
        zarr_file = os.path.join(config["data_directory_path"], "{name_data}.zarr")
    output:
        adata_file = os.path.join(config["dir_dataset"], "adata", "{name_data}.h5ad"),
        patches_file = os.path.join(config["dir_dataset"], "patches", "{name_data}.h5"),
        viz_file = os.path.join(config["dir_dataset"], "patches", "{name_data}_viz.png") if config["show_extracted_images"] else []
    params:
        size_subset = config["size_subset"],
        target_patch_size = config["target_patch_size"],
        show_extracted_images = config["show_extracted_images"],
        vis_width = config["vis_width"],
        adata_dir = os.path.join(config["dir_dataset"], "adata"),
        patches_dir = os.path.join(config["dir_dataset"], "patches")
    run:
        preprocess_spatial_transcriptomics(input, output, params)

rule create_gene_list:
    input:
        zarr_file = os.path.join(config["data_directory_path"], f"{ST_DATA_NAMES[0]}.zarr")
    output:
        gene_list = os.path.join(config["dir_dataset"], "var_genes.json")
    run:
        genes_json_mk(config["dir_dataset"], input.zarr_file)

rule create_cross_validation_splits:
    input:
        patches = expand(os.path.join(config["patch_save_dir"], "{name_data}.h5"), name_data=ST_DATA_NAMES),
        adata = expand(os.path.join(config["adata_save_dir"], "{name_data}.h5ad"), name_data=ST_DATA_NAMES)
    output:
        train = expand(os.path.join(config["splits_save_dir"], "train_{fold}.csv"), fold=range(config["n_fold"])),
        test = expand(os.path.join(config["splits_save_dir"], "test_{fold}.csv"), fold=range(config["n_fold"]))
    run:
        create_cross_validation_splits(config)

rule generate_embeddings:
    input:
        weights = config["weights_root"],
        train_split = os.path.join(config["splits_save_dir"], "train_{fold}.csv"),
        test_split = os.path.join(config["splits_save_dir"], "test_{fold}.csv")
    output:
        train_embeddings = directory(os.path.join(config["embed_dataroot"], "train_{fold}")),
        test_embeddings = directory(os.path.join(config["embed_dataroot"], "test_{fold}"))
    params:
        batch_size = config["batch_size"],
        num_workers = config["num_workers"],
        encoder = config["encoder"]
    run:
        generate_embeddings(input, output, params, config, wildcards.fold)

rule process_split:
    input:
        train_split = os.path.join(config["splits_save_dir"], "train_{fold}.csv"),
        test_split = os.path.join(config["splits_save_dir"], "test_{fold}.csv"),
        train_embeddings = os.path.join(config["embed_dataroot"], "train_{fold}"),
        test_embeddings = os.path.join(config["embed_dataroot"], "test_{fold}"),
        gene_list = os.path.join(config["dir_dataset"], "var_genes.json")
    output:
        model = os.path.join(config["results_dir"], "split{fold}",  f'model_{config["method"]}.pkl'),
        results = os.path.join(config["results_dir"], "split{fold}", "results.json"),
        summary = os.path.join(config["results_dir"], "split{fold}", "summary.json")
    params:
        method = config["method"],
        seed = config["seed"],
        normalize = config["normalize"]
    run:
        process_split(input, output, params, config, wildcards.fold)

rule merge_results:
    input:
        split_results = expand(os.path.join(config["results_dir"], "split{fold}", "results.json"), fold=range(config["n_fold"]))
    output:
        kfold_results = os.path.join(config["results_dir"], "results_kfold.json"),
        dataset_results = os.path.join(config["results_dir"], "dataset_results.json")
    run:
        merge_results(input, output, config)

