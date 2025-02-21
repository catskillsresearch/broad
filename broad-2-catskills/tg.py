from omegaconf import OmegaConf
config = OmegaConf.load('resources/config.yaml')

from hydra import hydra
diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance = hydra(config)

sweep_config = {
    "method": "grid",
    "metric": {"name": "train_loss", "goal": "minimize"},
    "parameters": {
        "diagnosis": {"values": diagnoses[0:1]},                      # , 'UC_NI', 'DC']
        "precision": {"values": ["16-mixed"]}, # , "32-true"]},
        "cudnn_benchmark": {"values": [False]}, # True, False}},
        "loss_function": {"values": ["mean_square_error", 
                                     "soft_spearman_proxy_loss",
                                     "mse_to_spearman_loss"]}, # , "average_euclidean_distance"
        "batch_size": {"value": 36000},
        "max_epochs": {"value": 200},
        "lr": {"value": 1e-3},
        "float32_matmul_precision": {"value": "high"},
    }
}
from bind_trainer import bind_trainer
trainer = bind_trainer(diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance)

import wandb
sweep_id = wandb.sweep(sweep_config, project="gene-encoder-decoder")
wandb.agent(sweep_id, trainer, count=3)
wandb.finish()
