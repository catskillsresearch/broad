import json, torch
from omegaconf import OmegaConf
from GeneExpressionAutoencoder import GeneExpressionAutoencoder
from read_assets_from_h5 import read_assets_from_h5
from load_adata import load_adata
from compute_metrics import compute_metrics
from visualize_task_graph import generate_mermaid_rules
from pp import pp

def train_autoencoder(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed);
    translator = GeneExpressionAutoencoder()
    translator.train()
    translator.to(device);
    
    # Load train
    assets, _ = read_assets_from_h5(config.all_h5_balanced_train_fn)
    X_train = assets['img']
    y_train = load_adata(config.all_h5ad_balanced_train_fn, normalize=config.normalize).values
    debug = False
    if debug:
        config.epochs = 1
        X_train = X_train[0:5*config.batch_size]
        y_train = y_train[0:5*config.batch_size]
    translator.fit(X_train, y_train, batch_size=config.batch_size, num_epochs=config.epochs, lr=0.0001)
    translator.save_weights(config.model_directory_path)

    # Load test
    assets, _ = read_assets_from_h5(config.all_h5_balanced_test_fn)
    X_test = assets['img']
    y_test = load_adata(config.all_h5ad_balanced_test_fn, normalize=config.normalize).values
    yhat_test = translator.predict(X_test)
    
    # Compute the evaluation metrics using the test data and predictions
    with open(config.gene_list, 'r') as f:
        genes = json.load(f)['genes']
    results = compute_metrics(y_test, yhat_test, genes=genes)
    results.update({'n_train': len(y_train), 'n_test': len(y_test)})
    with open(config.regression_results, 'w') as f:
        json.dump(results, f, sort_keys=True, indent=4)
    keys_to_print = ["n_train", "n_test", "pearson_mean", "l2_errors_mean", "r2_scores_mean", "l2_error_q1", "l2_error_q2", "l2_error_q3"]
    filtered_summary = {
        key: round(results[key], 4)
        for key in keys_to_print
        if key in results
    }
    pp(OmegaConf.create(filtered_summary))
