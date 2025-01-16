import torch, os
import pandas as pd
from H5Dataset import H5Dataset
from inf_encoder_factory import inf_encoder_factory
from post_collate_fn import post_collate_fn
from save_hdf5 import save_hdf5
import numpy as np
from tqdm import tqdm
from AnyInferenceEncoder import AnyInferenceEncoder

def generate_embeddings_eval(model_directory_path, input, output, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    timm_model_name = 'mobilenetv2_100.ra_in1k'
    model_path = f'{model_directory_path}/{timm_model_name}.pytorch_model.bin'
    encoder = AnyInferenceEncoder(weights_root=timm_model_name, weights_path=model_path)
    encoder.eval()
    encoder.to(device)
    tile_dataset = H5Dataset(str(input.patches), chunk_size=config.batch_size, img_transform=encoder.eval_transforms)
    tile_dataloader = torch.utils.data.DataLoader(
        tile_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=1
    )
    for batch_idx, batch in tqdm(enumerate(tile_dataloader), total=len(tile_dataloader)):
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
        save_hdf5(str(output.embeddings), asset_dict=asset_dict, mode=mode)
