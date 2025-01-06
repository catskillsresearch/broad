import os
from merge_results import merge_results

def rule_merge_results(config):
    # rule_merge_results:
    config.split_results = []
    for fold in range(config.n_fold):
        fold_dir = f"{config.results_dir}/split{fold}"
        os.makedirs(fold_dir, exist_ok=True)
        config.split_results.append(f'{fold_dir}/results.json')
    # outputs
    config.kfold_results = os.path.join(config.results_dir, "results_kfold.json")
    config.dataset_results = os.path.join(config.results_dir, "dataset_results.json")
    for fn in [config.kfold_results, config.dataset_results] + config.split_results:
        if not os.path.exists(fn):
            merge_results(config)
            return
