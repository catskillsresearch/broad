import torch
from post_collate_fn import post_collate_fn
from torch.utils.data import Dataset

class CombinedDataset(Dataset):
    def __init__(self, tile_dataset, y_train):
        self.tile_dataset = tile_dataset
        self.y_train = torch.FloatTensor(y_train)
        self.post_collate_fn = post_collate_fn
        self.eval_transforms = tile_dataset.img_transform  # Assuming this is where the transforms are stored

    def __len__(self):
        return len(self.y_train)

    def __getitem__(self, idx):
        batch_idx = idx // self.tile_dataset.chunk_size
        item_idx = idx % self.tile_dataset.chunk_size

        batch = self.tile_dataset[batch_idx]
        batch = self.post_collate_fn(batch)
        img = batch['imgs'][item_idx]

        # Apply eval_transforms (which includes input_transform)
        if self.eval_transforms:
            img = self.eval_transforms(img)

        return img, self.y_train[idx]
