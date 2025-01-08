import os

def concatenate_files(output_file):
    delimiter = "=" * 50 + "\n"
    file_extensions = ('.smk', '.py')
    
    with open(output_file, 'w') as outfile:
        for extension in file_extensions:
            for file_name in os.listdir('.'):
                if file_name.endswith(extension):
                    outfile.write(delimiter)
                    outfile.write(f"File: {file_name}\n")
                    outfile.write(delimiter)
                    
                    with open(file_name, 'r') as infile:
                        outfile.write(infile.read())
                    
                    outfile.write("\n\n")

# Output file name
output_file = "listing.txt"

concatenate_files(output_file)
print(f"Python and Snakemake files have been combined into {output_file}")
