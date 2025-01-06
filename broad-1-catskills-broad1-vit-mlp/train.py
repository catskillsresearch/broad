from config_yaml_mk import config_yaml_mk
from rule_preprocess_spatial_transcriptomics import rule_preprocess_spatial_transcriptomics
from rule_create_gene_list import rule_create_gene_list
from rule_create_cross_validation_splits import rule_create_cross_validation_splits
from rule_copy_weights import rule_copy_weights
from rule_generate_embeddings_then_process_split import rule_generate_embeddings_then_process_split
from rule_merge_results import rule_merge_results

def train(
    data_directory_path: str, # Path to the input data directory
    model_directory_path: str # Path to save the trained model and results
):
    print(data_directory_path, model_directory_path)
    config = config_yaml_mk (data_directory_path, model_directory_path) 
    rule_preprocess_spatial_transcriptomics(config)
    rule_create_gene_list(config)
    rule_create_cross_validation_splits(config)
    rule_copy_weights(config)
    rule_generate_embeddings_then_process_split(config)
    rule_merge_results(config)

if __name__=="__main__":
    data_directory_path = 'data'
    model_directory_path = 'resources'
    train(data_directory_path, model_directory_path)
