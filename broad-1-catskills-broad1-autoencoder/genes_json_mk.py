import spatialdata as sd
import os, json

def genes_json_mk(dir_dataset, zarr_file):
    print(f"\nProcessing: {zarr_file}\n")
    
    # Load the spatial transcriptomics data from the .zarr format
    sdata = sd.read_zarr(zarr_file)
    
    # Extract the list of gene names
    gene_name_list = sdata['anucleus'].var['gene_symbols'].values
    
    # Save the gene list to a JSON file
    gene_path = os.path.join(dir_dataset, 'var_genes.json')
    print(f"Save gene list in {gene_path}")
    data = {
        "genes": list(gene_name_list)
    }
    print("Total number of genes:", len(data["genes"]))
    with open(gene_path, "w") as f:
        json.dump(data, f, indent=4)
