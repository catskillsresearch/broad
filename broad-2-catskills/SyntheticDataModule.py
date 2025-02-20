import pytorch_lightning as pl

class SyntheticDataModule(pl.LightningDataModule):
    def __init__(self, batch_size=512, num_samples=10000):
        super().__init__()
        self.batch_size = batch_size
        self.num_samples = num_samples
        
    def prepare_data(self):
        # Generate synthetic data
        images = np.random.rand(self.num_samples, 32, 32, 3).astype(np.float32)
        genes = np.random.rand(self.num_samples, 460).astype(np.float32)
        
        # Convert to tensors
        self.images = torch.from_numpy(images)
        self.genes = torch.from_numpy(genes)
        
        # Create dataset and split
        full_dataset = TensorDataset(self.images, self.genes)
        self.train_ds, self.test_ds = random_split(
            full_dataset, 
            [int(0.8*self.num_samples), self.num_samples - int(0.8*self.num_samples)]
        )
        
    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True)
    
    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.batch_size)