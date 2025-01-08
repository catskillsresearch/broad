import torch, os
import pandas as pd
from types import SimpleNamespace
from H5Dataset import H5Dataset
from inf_encoder_factory import inf_encoder_factory
from post_collate_fn import post_collate_fn
from save_hdf5 import save_hdf5
import numpy as np
from glob import glob

def generate_embeddings(config):
    print("BEGIN generate_embeddings")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = inf_encoder_factory(config.encoder)(config.weights)
    encoder.eval()
    encoder.to(device)
    for split_type, split_file, output_dir in [("train", config.train_split, config.train_embeddings),
                                               ("test", config.test_split, config.test_embeddings)]:
        os.makedirs(output_dir, exist_ok=True)
        fns = glob(f'{output_dir}/*.h5')
        if len(fns):
            print("EXIT generate_embeddings")
            return
        split_df = pd.read_csv(split_file)
        
        for i in range(len(split_df)):
            sample_id = split_df.iloc[i]['sample_id']
            tile_h5_path = split_df.iloc[i]['patches_path']
            embed_path = os.path.join(output_dir, f'{sample_id}.h5')
            tile_dataset = H5Dataset(tile_h5_path, chunk_size=config.batch_size, img_transform=encoder.eval_transforms)
            tile_dataloader = torch.utils.data.DataLoader(
                tile_dataset,
                batch_size=1,
                shuffle=False,
                num_workers=config.num_workers
            )
            
            for batch_idx, batch in enumerate(tile_dataloader):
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
        print("END generate_embeddings")
