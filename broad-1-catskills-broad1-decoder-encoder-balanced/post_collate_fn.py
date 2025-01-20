import numpy as np
import torch

def post_collate_fn(batch):
    if isinstance(batch["imgs"], np.ndarray):
        batch["imgs"] = torch.from_numpy(batch["imgs"]).float()
    elif isinstance(batch["imgs"], torch.Tensor):
        batch["imgs"] = batch["imgs"].float()

    if isinstance(batch["coords"], np.ndarray):
        batch["coords"] = torch.from_numpy(batch["coords"]).float()
    elif isinstance(batch["coords"], torch.Tensor):
        batch["coords"] = batch["coords"].float()

    if batch["imgs"].dim() == 4:
        assert batch["imgs"].size(0) == 1
        batch["imgs"] = batch["imgs"].squeeze(0)

    if batch["coords"].dim() == 3:
        assert batch["coords"].size(0) == 1
        batch["coords"] = batch["coords"].squeeze(0)

    return batch
