import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader, TensorDataset, random_split

class ActualDataModule(pl.LightningDataModule):
    def __init__(self, images, genes, batch_size=512):
        super().__init__()
        self.batch_size = batch_size
        self.num_samples = len(images)
        
        # Convert to tensors
        self.images = torch.from_numpy(images).float()
        self.genes = torch.from_numpy(genes).float()
        
    def prepare_data(self):
        # Create dataset and split
        full_dataset = TensorDataset(self.images, self.genes)
        self.train_ds, self.test_ds = random_split(
            full_dataset, 
            [int(0.8*self.num_samples), self.num_samples - int(0.8*self.num_samples)]
        )
        
    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, num_workers=15)
    
    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.batch_size)
