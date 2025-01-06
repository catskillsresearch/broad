import os
from genes_json_mk import genes_json_mk

def rule_create_gene_list(config):
    zarr_file = os.path.join(config.data_directory_path, f"{config.list_ST_name_data[0]}.zarr")
    # output
    os.makedirs(config.dir_dataset, exist_ok=True)
    gene_list = os.path.join(config.dir_dataset, "var_genes.json")
    if not os.path.exists(gene_list):
        genes_json_mk(config.dir_dataset, zarr_file)
