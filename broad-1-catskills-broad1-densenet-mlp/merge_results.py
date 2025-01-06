import json
from merge_fold_results import merge_fold_results
from operator import itemgetter

def merge_results(config):
    libprobe_results_arr = []
    for result_file in config.split_results:
        with open(result_file, 'r') as f:
            libprobe_results_arr.append(json.load(f))
    
    kfold_results = merge_fold_results(libprobe_results_arr)
    p_corrs = sorted(kfold_results['pearson_corrs'], key=itemgetter('mean'), reverse=True)
    kfold_results['pearson_corrs'] = p_corrs
    
    with open(config.kfold_results, 'w') as f:
        json.dump(kfold_results, f, sort_keys=True, indent=4)
    
    enc_perfs = {
        'encoder_name': config['encoder'],
        'pearson_mean': float(round(kfold_results['pearson_mean'], 4)),
        'pearson_std': float(round(kfold_results['pearson_std'], 4)),
    }
    print("ENCODER PERFORMANCE IN TRAINING")
    print(enc_perfs)
    with open(config.dataset_results, 'w') as f:
        json.dump(enc_perfs, f, sort_keys=True, indent=4)
