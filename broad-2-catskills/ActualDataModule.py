import torch
import lightning.pytorch as pl
from torch.utils.data import DataLoader, TensorDataset, random_split
import torchvision.transforms.v2 as transforms  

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
            num_workers=1
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            num_workers=1
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size,
            num_workers=1
        )
