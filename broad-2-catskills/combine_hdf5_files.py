import h5py
import numpy as np
import os

def combine_hdf5_files(file_list, output_fpath='all.h5'):
    """
    Combine multiple HDF5 files into a single HDF5 file, modifying the 'barcode' asset.

    Parameters:
        file_list (list): List of HDF5 filenames to combine.
        output_fpath (str): Path to save the combined HDF5 file.

    Returns:
        str: Path of the combined HDF5 file.
    """
    
    # Initialize a dictionary to hold combined data
    combined_data = {}
    
    for h5_file in file_list:
        root_name = os.path.splitext(os.path.basename(h5_file))[0]  # Get the root name of the file
        
        with h5py.File(h5_file, 'r') as f:
            # Iterate through datasets in the current HDF5 file
            for key in f.keys():
                if key not in combined_data:
                    combined_data[key] = []
                
                # Handle the 'barcode' dataset specifically
                if key == 'barcode':
                    barcodes = f[key][:]
                    # Prepend root name to each barcode
                    modified_barcodes = [root_name.encode('utf-8') + b'_' + barcode for barcode in barcodes]
                    combined_data[key].extend(modified_barcodes)
                else:
                    # For other datasets, simply extend the data
                    combined_data[key].extend(f[key][:])
    
    # Convert lists back to numpy arrays for saving
    for key in combined_data:
        combined_data[key] = np.array(combined_data[key])
    
    # Save combined data into a new HDF5 file
    with h5py.File(output_fpath, 'w') as f:
        for key, data in combined_data.items():
            f.create_dataset(key, data=data)
    print(f"Combined file saved as {output_fpath}")
    return output_fpath

# Example usage:
# combined_file = combine_hdf5_files(['F1.h5', 'F2.h5', ...])
