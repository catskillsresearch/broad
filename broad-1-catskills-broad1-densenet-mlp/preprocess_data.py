import os
import spatialdata as sd
import numpy as np
from extract_spatial_positions import extract_spatial_positions
from process_and_visualize_image import process_and_visualize_image
from types import SimpleNamespace

def preprocess_data(input, output, params, config):
    config = SimpleNamespace(**config)
    fn = str(input.data_file)
    print("fn", type(fn), fn)
    os.system(f"ls -l {fn}")
    sdata = sd.read_zarr(fn)
    
    # Extract cell IDs and gene names
    cell_ids = list(sdata["cell_id-group"].obs.query("group == 'test' or group == 'validation'")["cell_id"])
    gene_names = list(sdata["anucleus"].var.index)
    
    # Extract spatial positions
    coords_center = extract_spatial_positions(sdata, cell_ids)
    barcodes = np.array(['x' + str(i).zfill(6) for i in list(cell_ids)])
    
    # Process and visualize image
    process_and_visualize_image(sdata, params.patch_save_dir, config.name_data, coords_center, 
                                config.target_patch_size, barcodes,
                                config.show_extracted_images, config.vis_width)
