import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
import lightning.pytorch as pl

class ActualDataModule(pl.LightningDataModule):
    def __init__(self, images, genes, batch_size=512, 
                 train_split=0.8, val_split=0.1, num_workers=16):
        super().__init__()
        # Input validation
        assert isinstance(images, (np.ndarray, torch.Tensor)), \
            "Images must be numpy array or torch.Tensor"
        assert isinstance(genes, (np.ndarray, torch.Tensor)), \
            "Genes must be numpy array or torch.Tensor"

        # Convert tensors to numpy arrays immediately
        self.images_np = images.cpu().numpy() if isinstance(images, torch.Tensor) else images
        self.genes_np = genes.cpu().numpy() if isinstance(genes, torch.Tensor) else genes
        
        self.batch_size = batch_size
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = 1.0 - (train_split + val_split)
        self.num_workers = num_workers
        self.dtype = None

    def prepare_data(self):
        # Additional safety conversion
        if not hasattr(self, 'images_np'):
            self.images_np = self.images.cpu().numpy() if isinstance(self.images, torch.Tensor) else self.images
        if not hasattr(self, 'genes_np'):
            self.genes_np = self.genes.cpu().numpy() if isinstance(self.genes, torch.Tensor) else self.genes

    def setup(self, stage=None):
        # Determine precision from trainer
        self.dtype = torch.float32
        if hasattr(self.trainer, 'precision'):
            if self.trainer.precision in ['16-mixed', '16']:
                self.dtype = torch.float16

        # Convert to pinned memory tensors
        images_tensor = torch.as_tensor(self.images_np, dtype=self.dtype).pin_memory()
        genes_tensor = torch.as_tensor(self.genes_np, dtype=self.dtype).pin_memory()

        # Create dataset and splits
        full_dataset = TensorDataset(images_tensor, genes_tensor)
        n_total = len(full_dataset)
        train_size = int(self.train_split * n_total)
        val_size = int(self.val_split * n_total)
        test_size = n_total - train_size - val_size

        self.train_ds, self.val_ds, self.test_ds = random_split(
            full_dataset, [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )

    def train_dataloader(self):
        return self._create_dataloader(self.train_ds, shuffle=True)

    def val_dataloader(self):
        return self._create_dataloader(self.val_ds)

    def test_dataloader(self):
        return self._create_dataloader(self.test_ds)

    def _create_dataloader(self, dataset, shuffle=False):
        return DataLoader(
            dataset,
            batch_size=max(2, self.batch_size),
            shuffle=shuffle,
            num_workers=self.num_workers,
            persistent_workers=True,
            pin_memory=True,
            collate_fn=self._safe_collate
        )

    def _safe_collate(self, batch):
        """Handle mixed precision and device placement"""
        images, genes = zip(*batch)
        return (
            torch.stack(images).to(self.dtype),
            torch.stack(genes).to(self.dtype)
        )
