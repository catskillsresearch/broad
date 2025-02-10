import scanpy as sc
import anndata as ad
import os

def combine_h5ad_files(file_list, output_file):
    """
    Combine multiple h5ad files into a single h5ad file,
    prepending each barcode and obs_name with the root name of the file it comes from.
    
    Parameters:
    file_list (list): List of paths to the h5ad files to be combined
    output_file (str): Path for the output combined h5ad file
    """
    adata_list = []
    
    for file in file_list:
        # Read each h5ad file
        adata = sc.read_h5ad(file)
        
        # Get the root name of the file to prepend to barcodes and obs_names
        root_name = os.path.splitext(os.path.basename(file))[0]

        # Prepend the root name to each obs_name (cell identifier)
        adata.obs_names = [f"{root_name}_{name}" for name in adata.obs_names]
        
        # Append modified AnnData object to the list
        adata_list.append(adata)
    
    # Combine all AnnData objects into a single 2D array
    combined_adata = ad.concat(
        adata_list,
        join='outer',
        merge='same',
        label='sample',
        keys=[os.path.splitext(os.path.basename(file))[0] for file in file_list]
    )
    
    # Save the combined data to a new h5ad file
    combined_adata.write_h5ad(output_file)
    
    print(f"Combined file saved as {output_file}")
    print(f"Number of samples combined: {len(file_list)}")
    return output_file