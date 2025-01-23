import os, gc
import numpy as np
from Patcher import Patcher
from read_assets_from_h5 import read_assets_from_h5
import matplotlib.pyplot as plt

def process_and_visualize_image(sdata, patch_save_dir, name_data, coords_center, target_patch_size, barcodes,
                                show_extracted_images=False, vis_width=1000):
    """
    Load and process the spatial image data, creates patches, saves them in an HDF5 file,
    and visualizes the extracted images and spatial coordinates.

    Parameters:
    -----------
    sdata: SpatialData
        A spatial data object containing the image to process ('HE_original') and associated metadata.
    patch_save_dir: str
        Directory where the resulting HDF5 file and visualizations will be saved.
    name_data: str
        Name used for saving the dataset.
    coords_center: array-like
        Coordinates of the regions to be patched (centroids of cell regions).
    target_patch_size: int
        Size of the patches to extract from the image.
    barcodes: array-like
        Barcodes associated with patches.
    show_extracted_images: bool, optional (default=False)
        If True, will show extracted images during the visualization phase.
    vis_width: int, optional (default=1000)
        Width of the visualization images.
    """

    # Load the image and transpose it to the correct format
    intensity_image = np.transpose(sdata['HE_original'].to_numpy(), (1, 2, 0))
    h5_path = os.path.join(patch_save_dir, name_data + '.h5')
    # Create the patcher object to extract patches (localized square sub-region of an image) from an image at specified coordinates.
    patcher = Patcher(
        image=intensity_image,
        coords=coords_center,
        patch_size_target=target_patch_size
    )

    # Build and Save patches to an HDF5 file
    patcher.to_h5(h5_path, extra_assets={'barcode': barcodes})  # SAVE

    # Visualization
    print("Visualization")
    if show_extracted_images:
        print("Extracted Images (high time and memory consumption...)")
        patcher.save_visualization(os.path.join(patch_save_dir, name_data + '_viz.png'), vis_width=vis_width) # SAVE

        print("Spatial coordinates")
        patcher.view_coord_points(vis_width=vis_width)
    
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

