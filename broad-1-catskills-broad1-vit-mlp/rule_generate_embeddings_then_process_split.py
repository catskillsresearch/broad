import os
from parallel_run import parallel_run
from generate_embeddings_then_process_split import generate_embeddings_then_process_split
from omegaconf import OmegaConf

def rule_generate_embeddings_then_process_split(config):
    # rule_generate_embeddings_then_process_split - PARALLEL 1:1
    jobs = []
    for fold in range(config.n_fold):
        conf = OmegaConf.create(config)
        conf.fold = fold
        conf.weights = conf.weights_root
        conf.train_split = f"{conf.splits_save_dir}/train_{fold}.csv"
        conf.test_split = f"{conf.splits_save_dir}/test_{fold}.csv"
        # outputs:
        conf.train_embeddings = f"{conf.embed_dataroot}/train_{fold}"
        conf.test_embeddings = f"{conf.embed_dataroot}/test_{fold}"
        conf.gene_list = f"{config.dir_dataset}/var_genes.json"
        conf.model = f"{config.results_dir}/split{fold}/model_{config.method}.pkl"
        conf.results = f"{config.results_dir}/split{fold}/results.json"
        conf.summary = f"{config.results_dir}/split{fold}/summary.json"
        if not os.path.exists(conf.results):
            jobs.append(conf)
    parallel_run(generate_embeddings_then_process_split, jobs)

if __name__=="__main__":
    from config_yaml_mk import config_yaml_mk
    data_directory_path = 'data'
    model_directory_path = 'resources'
    config = config_yaml_mk (data_directory_path, model_directory_path) 
    rule_generate_embeddings_then_process_split(config)
