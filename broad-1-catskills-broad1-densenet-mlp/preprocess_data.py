import os
import spatialdata as sd
import numpy as np
from extract_spatial_positions import extract_spatial_positions
from process_and_visualize_image import process_and_visualize_image
from types import SimpleNamespace

def preprocess_data(data_file_path, patch_save_dir, config):
    config = SimpleNamespace(**config)
    sdata = sd.read_zarr(data_file_path)
    
    # Extract cell IDs and gene names
    cell_ids = list(sdata["cell_id-group"].obs.query("group == 'test' or group == 'validation'")["cell_id"])
    gene_names = list(sdata["anucleus"].var.index)
    
    # Extract spatial positions
    coords_center = extract_spatial_positions(sdata, cell_ids)
    barcodes = np.array(['x' + str(i).zfill(6) for i in list(cell_ids)])
    
    # Process and visualize image
    process_and_visualize_image(sdata, patch_save_dir, config.name_data, coords_center, 
                                config.target_patch_size, barcodes,
                                config.show_extracted_images, config.vis_width)
