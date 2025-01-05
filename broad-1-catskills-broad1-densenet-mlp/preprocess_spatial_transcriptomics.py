# preprocess_functions.py

import os
import spatialdata as sd
import numpy as np
import warnings
from Patcher import Patcher
from extract_spatial_positions import extract_spatial_positions

def preprocess_spatial_transcriptomics(input, output, params):
    os.makedirs(params.adata_dir, exist_ok=True)
    os.makedirs(params.patches_dir, exist_ok=True)
    print(f"\nProcessing: {input.zarr_file}\n")
    
    # Load the spatial transcriptomics data from the .zarr format
    sdata = sd.read_zarr(input.zarr_file)
    
    # Extract the list of gene names
    gene_name_list = sdata['anucleus'].var['gene_symbols'].values
    
    # Sample the dataset if a subset size is specified
    if params.size_subset is not None:
        print("Sampling the dataset ...")
        rows_to_keep = list(sdata['anucleus'].obs.sample(n=min(params.size_subset, len(sdata['anucleus'].obs)), random_state=42).index)
    else:
        params.size_subset = len(sdata['anucleus'].obs)
        rows_to_keep = list(sdata['anucleus'].obs.sample(n=params.size_subset, random_state=42).index)
    
    # Extract spatial positions for 'train' cells
    cell_id_train = sdata['anucleus'].obs["cell_id"].values
    new_spatial_coord = extract_spatial_positions(sdata, cell_id_train)
    
    # Store new spatial coordinates into sdata
    sdata['anucleus'].obsm['spatial'] = new_spatial_coord
    
    # Create the gene expression dataset (Y)
    y_subtracted = sdata['anucleus'][rows_to_keep].copy()
    
    # Trick to set all index to same length to avoid problems when saving to h5
    y_subtracted.obs.index = ['x' + str(i).zfill(6) for i in y_subtracted.obs.index]
    
    # Save the gene expression data to an H5AD file
    y_subtracted.write(output.adata_file)
    
    for index in y_subtracted.obs.index:
        if len(index) != len(y_subtracted.obs.index[0]):
            warnings.warn("indices of y_subtracted.obs should all have the same length to avoid problems when saving to h5", UserWarning)
    
    # Extract spatial coordinates and barcodes (cell IDs) for the patches
    coords_center = y_subtracted.obsm['spatial']
    barcodes = np.array(y_subtracted.obs.index)
    
    # Load the image and transpose it to the correct format
    intensity_image = np.transpose(sdata['HE_original'].to_numpy(), (1, 2, 0))
    
    # Create the patcher object to extract patches from an image at specified coordinates
    patcher = Patcher(
        image=intensity_image,
        coords=coords_center,
        patch_size_target=params.target_patch_size
    )
    
    # Build and Save patches to an HDF5 file
    patcher.to_h5(output.patches_file, extra_assets={'barcode': barcodes})
    
    # Visualization
    if params.show_extracted_images:
        patcher.save_visualization((output.viz_file[0] if output.viz_file else None), vis_width=params.vis_width)

    print(f"Completed processing: {input.zarr_file}")
