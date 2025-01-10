import torch, os
import pandas as pd
from H5Dataset import H5Dataset
from inf_encoder_factory import inf_encoder_factory
from post_collate_fn import post_collate_fn
from save_hdf5 import save_hdf5
import numpy as np
from glob import glob
from tqdm import tqdm

def generate_embeddings(config, tile_h5_path, embed_path, label):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = inf_encoder_factory(config.encoder)(config.weights_root)
    encoder.eval()
    encoder.to(device)
    tile_dataset = H5Dataset(tile_h5_path, chunk_size=config.batch_size, img_transform=encoder.eval_transforms)
    tile_dataloader = torch.utils.data.DataLoader(
        tile_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config.num_workers
    )
    for batch_idx, batch in tqdm(enumerate(tile_dataloader), desc=label):
        batch = post_collate_fn(batch)
        imgs = batch['imgs'].to(device).float()
        with torch.inference_mode():
            if torch.cuda.is_available():
                with torch.amp.autocast('cuda', dtype=encoder.precision):
                    embeddings = encoder(imgs)
            else:
                embeddings = encoder(imgs)
        
        mode = 'w' if batch_idx == 0 else 'a'
        asset_dict = {'embeddings': embeddings.cpu().numpy()}
        asset_dict.update({key: np.array(val) for key, val in batch.items() if key != 'imgs'})
        save_hdf5(embed_path, asset_dict=asset_dict, mode=mode)


if __name__=="__main__":
    from omegaconf import OmegaConf
    config = OmegaConf.load('resources/config.yaml')
    train_regressor(config)
