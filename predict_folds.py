from H5Dataset import H5Dataset
from inf_encoder_factory import inf_encoder_factory
from load_adata import load_adata
from merge_dict import merge_dict
from merge_fold_results import merge_fold_results
from operator import itemgetter
from post_collate_fn import post_collate_fn
from read_assets_from_h5 import read_assets_from_h5
from save_hdf5 import save_hdf5
from save_model import save_model
from tqdm import tqdm
from train_test_reg import train_test_reg
from types import SimpleNamespace
import numpy as np
import os, json, torch
import pandas as pd

def predict_folds(config):
    args = SimpleNamespace(**config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = os.listdir(args.splits_save_dir)
    n_splits = len(splits) // 2
    # Loop through each split and perform predictions
    libprobe_results_arr = []
    for fold in range(n_splits):
        train_split = os.path.join(args.splits_save_dir, f'train_{fold}.csv')
        test_split = os.path.join(args.splits_save_dir, f'test_{fold}.csv')
        kfold_save_dir = os.path.join(args.results_dir, f'split{fold}')
        os.makedirs(kfold_save_dir, exist_ok=True)  # CREATE DIR
        """ Predict a single split for a single model """

        # Ensure paths to train and test split files are correct
        if not os.path.isfile(train_split):
            train_split = os.path.join(args.dir_dataset, 'splits', train_split)    # CREATE DIR
        if not os.path.isfile(test_split):
            test_split = os.path.join(args.dir_dataset, 'splits', test_split)    # CREATE DIR
        # Read train and test split CSV files
        train_df = pd.read_csv(train_split) # INPUT
        test_df = pd.read_csv(test_split) # INPUT
        # Directory to save embedding results
        embedding_dir = args.embed_dataroot
        os.makedirs(embedding_dir, exist_ok=True)  # CREATE DIR
        # Embedding process
        encoder: InferenceEncoder = inf_encoder_factory(args.encoder)(args.weights_root)
        # Loop over train and test splits to generate embeddings
        for split in [train_df, test_df]:
            for i in range(len(split)):
                sample_id = split.iloc[i]['sample_id']
                tile_h5_path = os.path.join(args.dir_dataset, split.iloc[i]['patches_path'])
                assert os.path.isfile(tile_h5_path)
                embed_path = os.path.join(embedding_dir, f'{sample_id}.h5')
                print(f"Generating embeddings for {embed_path} ...")
                # Set encoder to evaluation mode and move it to the device
                encoder.eval()
                encoder.to(device)
                # Create dataset and dataloader for tiles
                tile_dataset = H5Dataset(tile_h5_path, chunk_size=args.batch_size, img_transform=encoder.eval_transforms)
                tile_dataloader = torch.utils.data.DataLoader(
                    tile_dataset,
                    args.batch_size=1,
                    shuffle=False,
                    args.num_workers=args.num_workers
                )
                # Generate and save embeddings
                encoder.eval()
                # Iterate over the batches in the tile_dataloader
                for batch_idx, batch in tqdm(enumerate(tile_dataloader), total=len(tile_dataloader)):
                    batch = post_collate_fn(batch)
                    imgs = batch['imgs'].to(device).float()
                    # Apply encoder on images
                    with torch.inference_mode():
                        if torch.cuda.is_available():  # Use mixed encoder.precision only if CUDA is available
                            with torch.amp.autocast('cuda', dtype=encoder.precision):
                                embeddings = encoder(imgs)
                        else:  # No mixed encoder.precision on CPU
                            embeddings = encoder(imgs)
                    # Set mode to 'w' for the first batch, 'a' for appending subsequent batches
                    mode = 'w' if batch_idx == 0 else 'a'
                    # Create a dictionary with embeddings and other relevant data to save
                    asset_dict = {'embeddings': embeddings.cpu().numpy()}
                    asset_dict.update({key: np.array(val) for key, val in batch.items() if key != 'imgs'})
                    # Save the embeddings to the HDF5 file
                    save_hdf5(embed_path, asset_dict=asset_dict, mode=mode)  # OUTPUT Cumulative append, for loop is one file save

        # Initialize dictionary to hold data for both splits
        all_split_assets = {}
        gene_list = args.gene_list
        # Load gene list for expression data
        with open(os.path.join(args.dir_dataset, gene_list), 'r') as f:
            genes = json.load(f)['genes'] # INPUT
        # Process train and test splits
        for split_key, split in zip(['train', 'test'], [train_df, test_df]):
            split_assets = {}
            for i in tqdm(range(len(split))):
                # Get sample ID, embedding path and gene expression path
                sample_id = split.iloc[i]['sample_id']
                embed_path = os.path.join(embedding_dir, f'{sample_id}.h5')
                expr_path = os.path.join(args.dir_dataset, split.iloc[i]['expr_path'])
                # Read embedding data and gene expression data
                assets, _ = read_assets_from_h5(embed_path) # INPUT
                barcodes = assets['barcodes'].flatten().astype(str).tolist()
                adata = load_adata(expr_path, genes=genes, barcodes=barcodes, normalize=args.normalize) # INPUT
                assets['adata'] = adata.values
                # Merge assets for the split
                split_assets = merge_dict(split_assets, assets)
            # Concatenate all data in the split
            for key, val in split_assets.items():
                split_assets[key] = np.concatenate(val, axis=0)
            all_split_assets[split_key] = split_assets
        # Assign data to X and y variables for training and testing
        X_train, y_train = all_split_assets['train']['embeddings'], all_split_assets['train']['adata']
        X_test, y_test = all_split_assets['test']['embeddings'], all_split_assets['test']['adata']
        print("\n--REGRESSION--\n")
        # Perform regression using the specified method
        reg, linprobe_results = train_test_reg(X_train, X_test, y_train, y_test, random_state=args.seed, genes=genes, method=args.method)
        # OUTPUT the trained regression model
        model_path = save_model(reg, kfold_save_dir, args.method) # OUTPUT
        # Summarize results for the current fold
        probe_summary = {}
        probe_summary.update({'n_train': len(y_train), 'n_test': len(y_test)})
        probe_summary.update({key: val for key, val in linprobe_results.items()})
        with open(os.path.join(kfold_save_dir, f'results.json'), 'w') as f:
            json.dump(linprobe_results, f, sort_keys=True, indent=4) # OUTPUT
        with open(os.path.join(kfold_save_dir, f'summary.json'), 'w') as f:
            json.dump(probe_summary, f, sort_keys=True, indent=4) # OUTPUT
        libprobe_results_arr.append(linprobe_results)

    # Merge and save k-fold results
    kfold_results = merge_fold_results(libprobe_results_arr)
    with open(os.path.join(args.results_dir, f'results_kfold.json'), 'w') as f:
        p_corrs = kfold_results['pearson_corrs']
        p_corrs = sorted(p_corrs, key=itemgetter('mean'), reverse=True)
        kfold_results['pearson_corrs'] = p_corrs
        json.dump(kfold_results, f, sort_keys=True, indent=4)  # CREATE DIR

    enc_perfs = {
        'encoder_name': args.encoder,
        'pearson_mean': round(kfold_results['pearson_mean'], 4),
        'pearson_std': round(kfold_results['pearson_std'], 4),
    }
    with open(os.path.join(args.results_dir, 'dataset_results.json'), 'w') as f:
        json.dump(enc_perfs, f, sort_keys=True, indent=4)  # OUTPUT

    return kfold_results
