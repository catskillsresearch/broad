import torch
import lightning.pytorch as pl
from torch.utils.data import DataLoader, TensorDataset, random_split

num_workers = 16

class ActualDataModule(pl.LightningDataModule):
    def __init__(self, images, genes, batch_size=512, train_split=0.8, val_split=0.1):
        super().__init__()
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = 1.0 - (train_split + val_split)
        self.batch_size = batch_size
        self.images = torch.from_numpy(images)
        self.genes = torch.from_numpy(genes)
        # Don't convert precision in init - wait for setup
        self.dtype = None

    def setup(self, stage=None):
        # Determine precision based on trainer settings
        if hasattr(self.trainer, 'precision'):
            if self.trainer.precision in ['16-mixed', '16']:
                self.dtype = torch.float16
            else:
                self.dtype = torch.float32
        else:
            self.dtype = torch.float32

        # Convert data to the appropriate precision
        self.images = self.images.to(self.dtype)
        self.genes = self.genes.to(self.dtype)

        full_dataset = TensorDataset(self.images, self.genes)
        train_size = int(self.train_split * len(self.images))
        val_size = int(self.val_split * len(self.images))
        test_size = len(self.images) - train_size - val_size
        self.train_ds, self.val_ds, self.test_ds = random_split(
            full_dataset, [train_size, val_size, test_size]
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=self.collate_fn
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            num_workers=num_workers,
            collate_fn=self.collate_fn
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size,
            num_workers=num_workers,
            collate_fn=self.collate_fn
        )

    def collate_fn(self, batch):
        images, genes = zip(*batch)
        images = torch.stack(images)
        genes = torch.stack(genes)
        
        # Use the stored dtype for conversion
        if self.dtype is not None:
            return images.to(self.dtype), genes.to(self.dtype)
        return images, genes

    def on_before_batch_transfer(self, batch, dataloader_idx):
        # Additional safety check to ensure precision matching
        if self.dtype is not None:
            x, y = batch
            return x.to(self.dtype), y.to(self.dtype)
        return batch
