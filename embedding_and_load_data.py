import os
from inf_encoder_factory import inf_encoder_factory
from generate_embeddings import generate_embeddings
from read_assets_from_h5 import read_assets_from_h5

def embedding_and_load_data(name_data, dir_processed_dataset_test, test_embed_dir, args, device):
    """
    Embedding of the images using the specified encoder and load the resulting data.

    Args:
    - name_data (str): The name of the data to process.
    - dir_processed_dataset_test (str): Directory where the processed test dataset is stored.
    - test_embed_dir (str): Directory where the embeddings should be saved.
    - args (namespace): Arguments object containing parameters like encoder, batch_size, etc.
    - device (torch.device): The device (CPU or GPU) to perform computations on.

    Returns:
    - assets (dict): Dictionary containing the 'barcodes', 'coords', and 'embeddings' from the embedded data.
    """

    # Print the encoder being used
    print(f"Embedding images using {args.encoder} encoder")

    # Create encoder based on the specified model and load its weights
    encoder = inf_encoder_factory(args.encoder)(args.weights_root)

    # Define the path for the patches data (h5 file)
    tile_h5_path = os.path.join(dir_processed_dataset_test, "patches", f'{name_data}.h5')

    # Check if the file exists
    assert os.path.isfile(tile_h5_path), f"Patches h5 file not found at {tile_h5_path}"

    # Define the embedding output path
    embed_path = os.path.join(test_embed_dir, f'{name_data}.h5')

    # Generate the embeddings and save them to the defined path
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
    embed_tiles(tile_dataloader, encoder, embed_path, device, encoder.precision)

    # Load the embeddings and related assets
    assets, _ = read_assets_from_h5(embed_path)

    # Extract cell IDs and convert to a list of strings
    # The cell IDs are not necessary because the images are kept in the same order as the gene expression data
    cell_ids = assets['barcodes'].flatten().astype(str).tolist()

    return assets
