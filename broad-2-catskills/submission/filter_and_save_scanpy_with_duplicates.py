import scanpy as sc
import pandas as pd

def filter_and_save_scanpy_with_duplicates(fn, barcodes, idx, fn1):
    # Read the original scanpy file
    adata = sc.read_h5ad(fn)
    
    # Convert AnnData to DataFrame
    df_adata = adata.to_df()
    
    # Filter the DataFrame by barcodes[idx], retaining duplicates
    filtered_df = df_adata.loc[barcodes[idx]]
    
    # Create a new AnnData object from the filtered DataFrame
    filtered_adata = sc.AnnData(filtered_df)
    
    # Copy over the original metadata (obs and var) for consistency
    filtered_adata.obs = adata.obs.loc[filtered_df.index].copy()
    filtered_adata.var = adata.var.copy()
    
    # Save the filtered AnnData object to a new file without making names unique
    filtered_adata.write_h5ad(fn1, compression='gzip')
    
    print(f"Filtered scanpy file saved to {fn1}")
