import h5py
import numpy as np

def sample_h5_by_indices(input_file, output_file, indices):
    with h5py.File(input_file, 'r') as input_h5, h5py.File(output_file, 'w') as output_h5:
        for key in input_h5.keys():
            if isinstance(input_h5[key], h5py.Dataset):
                # Read the entire dataset
                full_data = input_h5[key][:]
                # Select the desired indices
                sampled_data = full_data[indices]
                # Create a new dataset with the sampled data
                output_h5.create_dataset(key, data=sampled_data)
            elif isinstance(input_h5[key], h5py.Group):
                group = output_h5.create_group(key)
                for subkey in input_h5[key].keys():
                    # Read the entire dataset within the group
                    full_data = input_h5[key][subkey][:]
                    # Select the desired indices
                    sampled_data = full_data[indices]
                    # Create a new dataset with the sampled data
                    group.create_dataset(subkey, data=sampled_data)

    print(f"Sampled data saved to {output_file}")
