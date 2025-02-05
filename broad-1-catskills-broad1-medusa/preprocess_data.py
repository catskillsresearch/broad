import os
import spatialdata as sd
import numpy as np
from extract_spatial_positions import extract_spatial_positions
from Patcher import Patcher
from read_assets_from_h5 import read_assets_from_h5
import matplotlib.pyplot as plt

def preprocess_data(data_file_path, patch_save_dir, config):

    sdata = sd.read_zarr(data_file_path)
    
    # Extract cell IDs and gene names
    cell_ids = list(sdata["cell_id-group"].obs.query("group == 'test' or group == 'validation'")["cell_id"])
    gene_names = list(sdata["anucleus"].var.index)
    
    # Extract spatial positions
    coords_center = extract_spatial_positions(sdata, cell_ids)
    barcodes = np.array(['x' + str(i).zfill(6) for i in list(cell_ids)])
    
    # Load the image and transpose it to the correct format
    intensity_image = np.transpose(sdata['HE_original'].to_numpy(), (1, 2, 0))
    h5_path = os.path.join(patch_save_dir, config.name_data + '.h5')

    # Create the patcher object to extract patches (localized square sub-region of an image) from an image at specified coordinates.
    patcher = Patcher(
        image=intensity_image,
        coords=coords_center,
        patch_size_target=config.target_patch_size
    )

    # Build and Save patches to an HDF5 file
    patcher.to_h5(h5_path, extra_assets={'barcode': barcodes})  # SAVE

    # Visualization
    print("Visualization")
    if config.show_extracted_images:
        print("Extracted Images (high time and memory consumption...)")
        patcher.save_visualization(os.path.join(patch_save_dir, config.name_data + '_viz.png'), vis_width=config.vis_width) # SAVE

        print("Spatial coordinates")
        patcher.view_coord_points(vis_width=config.vis_width)
    
        # Display some example images from the created dataset
        print("Examples from the created .h5 dataset")
        assets, _ = read_assets_from_h5(h5_path)

        n_images = 3
        fig, axes = plt.subplots(1, n_images, figsize=(15, 5))
        for i in range(n_images):
            axes[i].imshow(assets["img"][i])
        for ax in axes:
            ax.axis('off')
        plt.show()


if __name__=="__main__":
    from omegaconf import OmegaConf
    config = OmegaConf.load('resources/config.yaml')
    data_file_path = '/home/catskills/Desktop/broad/broad1-vit-mlp-1fold-balanced/data/UC1_I.zarr'
    patch_save_dir = '/home/catskills/Desktop/broad/broad1-vit-mlp-1fold-balanced/resources/processed_dataset_test/patches'
    preprocess_data(data_file_path, patch_save_dir, config)