import torch, os
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning import Trainer
from find_best_checkpoint import find_best_checkpoint

def fit(Model, X, y, genecov, flavor, initial_lr, batch_size=512, num_epochs=100, log_dir='./logs'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision('high')
    
    # Assuming X and y are your data and labels
    X_train, X_test, y_train, y_test = train_test_split(
        X, 
        y, 
        test_size=0.2 # , random_state=42   # Reproducibility
    )
    print('batch_size', batch_size)
    # Prepare datasets and data loaders
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train).permute(0,3,1,2).float(),  # Channel-first
                     torch.from_numpy(y_train).float()),
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,        # No multiprocessing for in-memory data
        pin_memory=True,
        persistent_workers=False   
        )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test).permute(0,3,1,2).float(),  # Channel-first
                     torch.from_numpy(y_test).float()),
        batch_size=batch_size,
        num_workers=8
    )

    # Define logger and checkpoint callback
    logger = TensorBoardLogger(
        save_dir='logs',
        name='gene_expression',
        version=flavor  # Unique directory per flavor
    )
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(logger.log_dir, "checkpoints"),
        filename=flavor + "-{step}-{val_hard_spearman:.6f}",
        monitor="val_hard_spearman",
        mode="max",
        save_top_k=3
    )

    early_stopping = EarlyStopping(
        monitor='val_hard_spearman',  # Matches your validation metric
        mode='max',                   # Maximize Spearman correlation
        patience=5,                  # Wait 5 epochs with no improvement
        min_delta=0.001,             # Minimum meaningful improvement
        verbose=True,
        divergence_threshold=-0.5,  # Stop if correlation becomes negative
        check_finite=True           # Stop on NaN/inf values
    )
    
    # Define trainer
    trainer = Trainer(
        #precision='16-mixed',
        precision='32-true',
        accelerator='auto',
        enable_model_summary=True,
        benchmark=True, # Enable cudnn benchmarking       
        max_epochs=num_epochs,
        log_every_n_steps=1,
        logger=logger,
        callbacks=[checkpoint_callback, early_stopping],
        devices=1
    )
    checkpoint_dir = os.path.join("logs", "gene_expression", diagnosis, "checkpoints")
    ckpt_path = find_best_checkpoint(checkpoint_dir)  # Implement this
    if ckpt_path:
        print("FOUND BEST CHECKPOINT", ckpt_path)

    if ckpt_path:
        model = Model.load_from_checkpoint(
            ckpt_path,
            gene_covariance=genecov,
            flavor=diagnosis,
            initial_lr = initial_lr,
            n_training_samples=len(X),  # Pass actual training data size
            batch_size=batch_size
        )
        # After loading checkpoint, force gradient computation for SE layers
        for name, param in model.named_parameters():
            if 'se' in name and 'encoder' in name:
                param.requires_grad = True
    else:
        model = Model(genecov, diagnosis, initial_lr, 
                      n_training_samples=len(X),  # Pass actual training data size
                      batch_size=batch_size)

    model.to(device).eval()      
    print(model)

    # Calculate stats BEFORE training starts
    model.data_mean = torch.tensor(X.mean(axis=(0,1,2)), device=device)
    model.data_std = torch.tensor(X.std(axis=(0,1,2)), device=device)
    print("model.data_mean shape", model.data_mean.shape)
    print("model.data_std shape", model.data_std.shape)

    model.train()
        
    trainer.fit(model, train_loader, test_loader)

if __name__ == "__main__":
    from omegaconf import OmegaConf
    from hydra import hydra
    from GeneExpressionAutoencoder import GeneExpressionAutoencoder
    config = OmegaConf.load('resources/config.yaml')
    diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance = hydra(config)
    batch_size = 472 # 346 # 256# 128 # 440
    num_epochs = 1000
    initial_lr=3e-5
    for diagnosis in diagnoses[0:1]:
        mask = diagnosis_mask[diagnosis]
        X, y, genecov = X_train_diagnosis[diagnosis], y_train_diagnosis[diagnosis], gene_covariance[diagnosis]
        fit(GeneExpressionAutoencoder, X, y, genecov, diagnosis, initial_lr,
            batch_size=batch_size,
            num_epochs=num_epochs)