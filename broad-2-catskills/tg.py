import torch, wandb, os, glob
import lightning.pytorch as pl
import torchvision.transforms.v2 as transforms  
from lightning.pytorch import LightningModule
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.callbacks import ModelCheckpoint 
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf
from set_random_seeds import set_random_seeds
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from read_assets_from_h5 import read_assets_from_h5
from load_adata import load_adata
import numpy as np
from relabel import relabel

config = OmegaConf.load('resources/config.yaml')
diagnoses = ['UC_I', 'UC_NI', 'DC']
assets, _ = read_assets_from_h5(config.all_h5_balanced_train_fn)
X_train = assets['img']
y_train = load_adata(config.all_h5ad_balanced_train_fn, normalize=config.normalize).values
labels = assets['barcode'][:,0]
labels = np.vectorize(lambda x: x.decode('utf-8').split('_x')[0])(labels)
labels = np.vectorize(relabel)(labels)
diagnosis_mask = {label: labels == label for label in diagnoses}

# Input validation
assert not np.isnan(X_train).any(), "NaN values found in training images"
assert not np.isinf(y_train).any(), "Inf values found in training labels"

X_train_diagnosis = {diagnosis: X_train[mask] for diagnosis, mask in diagnosis_mask.items()}
y_train_diagnosis = {diagnosis: y_train[mask] for diagnosis, mask in diagnosis_mask.items()}

gene_covariance = {}
for diagnosis, mask in diagnosis_mask.items():
    genes_matrix = y_train[mask]
    centered = genes_matrix - genes_matrix.mean(axis=0)
    gene_covariance[diagnosis] =  (centered.T @ centered) / (genes_matrix.shape[0] - 1)

sweep_config = {
    "method": "grid",
    "metric": {"name": "train_loss", "goal": "minimize"},
    "parameters": {
        "diagnosis": {"values": diagnoses[0:1]},                      # , 'UC_NI', 'DC']
        "precision": {"values": ["16-mixed"]}, # , "32-true"]},
        "cudnn_benchmark": {"values": [False]}, # True, False}},
        "loss_function": {"values": ["covariance_aware_loss"]}, # "mse_to_spearman_loss"]}, 
        # "mean_square_error", "average_euclidean_distance", "soft_spearman_proxy_loss",
        "batch_size": {"value": 36000},
        "max_epochs": {"value": 1000},
        "lr": {"values": [1e-4]}, # 1e-2, 1e-3, 
        "float32_matmul_precision": {"value": "high"},
    }
}

class ActualDataModule(pl.LightningDataModule):
    def __init__(self, images, genes, batch_size=512):
        super().__init__()
        self.batch_size = batch_size
        self.images = torch.from_numpy(images).float()
        self.genes = torch.from_numpy(genes).float()
        self.setup()  # Force immediate setup for manual loader access

    def setup(self, stage=None):
        full_dataset = TensorDataset(self.images, self.genes)
        train_size = int(0.80 * len(self.images))
        val_size = int(0.15 * len(self.images))
        test_size = len(self.images) - train_size - val_size
        self.train_ds, self.val_ds, self.test_ds = random_split(
            full_dataset, [train_size, val_size, test_size]
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            num_workers=4
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size,
            num_workers=4
        )

def soft_spearman_proxy(y_hat, y):
    # Standardize predictions and true values along the batch dimension.
    y_hat_std = (y_hat - y_hat.mean(dim=0, keepdim=True)) / (y_hat.std(dim=0, keepdim=True) + 1e-6)
    y_std = (y - y.mean(dim=0, keepdim=True)) / (y.std(dim=0, keepdim=True) + 1e-6)
    # Compute per-feature correlation (approximate differentiable correlation)
    corr_per_feature = torch.sum(y_hat_std * y_std, dim=0) / (y_hat_std.shape[0] - 1)
    # Return the average correlation over features.
    return corr_per_feature.mean()

def average_euclidean_distance(y_hat, y, gene_covariance):
    return torch.mean(torch.norm(y_hat - y, p=2, dim=1))

def soft_spearman_proxy_loss(y_hat, y, gene_covariance):
    return -soft_spearman_proxy(y_hat, y)

def mean_square_error(y_hat, y, gene_covariance):
    return nn.functional.mse_loss(y_hat, y)

def smooth_transition(x, threshold, sharpness=20):  # Reduced from 100
    return 1 / (1 + torch.exp(-sharpness * (x - threshold)))

def mse_to_spearman_loss(y_hat, y, gene_covariance, mse_threshold=0.3):  # Increased threshold
    mse = mean_square_error(y_hat, y)
    spearman = soft_spearman_proxy_loss(y_hat, y)
    weight = smooth_transition(mse, mse_threshold)
    combined = weight * mse + (1 - weight) * spearman   
    return combined

def covariance_aware_loss(y_hat, y, gene_covariance):
    residuals = y_hat - y  # (batch_size, 460)
    
    # Batch-friendly quadratic form
    quad_form = torch.einsum('bi,ij,bj->b', residuals, gene_covariance, residuals)
    
    return torch.mean(quad_form)  # Scalar loss


class GeneEncoderDecoder(LightningModule):
    def __init__(self, lr=1e-3, loss_function = "mean_square_error", gene_covariance=None):
        super().__init__()
        # Simplified encoder with strategic dropout
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*32*3, 512),  # Reduced from 1024
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),  # Reduced dropout rate for smaller network
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1)  # Minimal dropout in final layer
        )
        # Simplified decoder with targeted dropout
        self.decoder = nn.Sequential(
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),  # Matched encoder dropout
            nn.Linear(512, 460)  # Direct to output
        )
        self.lr = lr
        self.set_loss_function(loss_function)
        # Initialize containers to store outputs for weighted aggregation
        self._val_step_outputs = []
        self._test_step_outputs = []
        # Covariance matrix
        # https://www.perplexity.ai/search/this-model-is-not-getting-a-te-a.lXXzCtQGCD.OpiF1KzCg
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gene_covariance = torch.from_numpy(gene_covariance).float().to(device)
        assert self.gene_covariance.shape == (460, 460), "Must be square matrix matching gene count"
        assert torch.allclose(self.gene_covariance, self.gene_covariance.T), "Should be symmetric"
        self.save_hyperparameters()

    def set_loss_function(self, loss_function):
        self.loss_function = loss_function
        self.lossFn = eval(loss_function)

    def loss_fn(self, y_hat, y):
        return self.lossFn(y_hat, y, self.gene_covariance)

    def training_step(self, batch, batch_idx):
        x, y = batch
        z = self.encoder(x)
        y_hat = self.decoder(z)
        loss = self.loss_fn(y_hat, y)
        self.log("train_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        loss = self.loss_fn(y_hat, y)
        batch_size = x.size(0)
        # Save the loss and batch size for later aggregation
        self._val_step_outputs.append({"loss": loss, "batch_size": batch_size})
        # Log the per-batch value if desired
        self.log("val_loss", loss, prog_bar=True, on_epoch=True, on_step=False)

    def on_validation_epoch_end(self):
        total_loss = 0.0
        total_samples = 0
        for out in self._val_step_outputs:
            # Multiply the per-batch average loss by the batch size
            total_loss += out["loss"].item() * out["batch_size"]
            total_samples += out["batch_size"]
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        self.log("avg_val_loss", avg_loss, prog_bar=True)
        # Clear the stored outputs for the next epoch
        self._val_step_outputs.clear()

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.decoder(self.encoder(x))
        loss = self.loss_fn(y_hat, y)
        batch_size = x.size(0)
        self._test_step_outputs.append({"test_loss": loss, "batch_size": batch_size})
        # For test_step returning a loss is optional here
        return loss

    def on_test_epoch_end(self):
        total_loss = 0.0
        total_samples = 0
        for out in self._test_step_outputs:
            total_loss += out["test_loss"].item() * out["batch_size"]
            total_samples += out["batch_size"]
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        self.log("avg_test_loss", avg_loss, prog_bar=True)
        self._test_step_outputs.clear()
    
    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = {
            "scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, 
                patience=3,
                verbose=True
            ),
            "monitor": "val_loss",
            "interval": "epoch",
            "frequency": 1
        }
        return [optimizer], [scheduler]

class ResetEarlyStopping(EarlyStopping):
    def on_load_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        super().on_load_checkpoint(trainer, pl_module, checkpoint)
        
        # Preserve best score but reset patience counters
        self.wait_count = 0
        self.stopped_epoch = 0
        
        # Initialize best_score if None (critical fix)
        if self.best_score is None:
            self.best_score = torch.tensor(torch.inf if self.mode == "min" else -torch.inf)

def bind_trainer(diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance):
    def trainer():
        with wandb.init() as run:
            set_random_seeds()
            torch.backends.cudnn.benchmark = run.config.cudnn_benchmark
            torch.set_float32_matmul_precision(run.config.float32_matmul_precision)
            dgn = run.config.diagnosis
            mask = diagnosis_mask[dgn]
            images, genes, genecov = X_train_diagnosis[dgn], y_train_diagnosis[dgn], gene_covariance[dgn]
            run.name = f"genes_{run.config.diagnosis}_{run.config.loss_function}_{run.config.lr}"   
            dm = ActualDataModule(images, genes, batch_size=run.config.batch_size)
            dm.prepare_data()
            model = GeneEncoderDecoder(lr=run.config.lr, gene_covariance = genecov, loss_function = run.config.loss_function)
            # Initialize checkpoint callback first
            checkpoint_callback = ModelCheckpoint(
                monitor="val_loss",
                mode="min",
                save_top_k=1,
                dirpath=f"checkpoints/{run.name}/",
                filename="best-{epoch:02d}-{val_loss:.2f}",
                auto_insert_metric_name=False
            )
            # Checkpoint validation logic
            ckpt_path = None
            if os.path.exists(checkpoint_callback.dirpath):
                try:
                    # Get best model path through official callback property
                    best_path = checkpoint_callback.best_model_path
                    # Validate path exists and has correct format
                    if best_path and os.path.isfile(best_path) and best_path.endswith(".ckpt"):
                        ckpt_path = best_path
                        print(f"Resuming from validated checkpoint: {ckpt_path}")
                    else:
                        print("Invalid checkpoint path format, starting fresh")
                except Exception as e:
                    print(f"Checkpoint validation failed: {str(e)}")
            # Replace existing early stopping with reset-capable version
            early_stop_callback = ResetEarlyStopping(  # Use modified callback
                        monitor="val_loss",
                        patience=10,
                        min_delta=0.001,
                        mode="min",
                        verbose=True
                    )
            pltrainer = Trainer(
                precision=run.config.precision,
                max_epochs=run.config.max_epochs,
                logger=WandbLogger(),
                enable_progress_bar=True,
                gradient_clip_val=0.5,  # Helps with FP16 stability
                log_every_n_steps=1,
                callbacks=[early_stop_callback, checkpoint_callback],  # add early stopping callback here
                #profiler="simple",
                #callbacks=[pl.callbacks.DeviceStatsMonitor()],  # New callback
            )
            pltrainer.fit(model, datamodule=dm, ckpt_path=ckpt_path)
            pltrainer.test(model, datamodule=dm)
    return trainer

trainer = bind_trainer(diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance)
sweep_id = wandb.sweep(sweep_config, project="gene-encoder-decoder")
wandb.agent(sweep_id, trainer, count=3)
wandb.finish()
