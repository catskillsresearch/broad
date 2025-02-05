import h5py
import numpy as np
from collections import defaultdict
from class_of_barcode import class_of_barcode

def balance_classes_and_split(h5_file_path, train_test_split=0.9):
    with h5py.File(h5_file_path, 'r') as f:
        barcodes = f['barcode'][:,0]
    
    # Extract class information from barcodes
    class_dict = defaultdict(list)
    for i, barcode in enumerate(barcodes):
        class_name = class_of_barcode(barcode)
        class_dict[class_name].append(i)
    
    # Find the class with the maximum number of samples
    max_samples = max(len(indices) for indices in class_dict.values())
    
    # Balance classes and split into train and test
    train_indices = []
    test_indices = []
    
    for class_name, indices in class_dict.items():
        if len(indices) < max_samples:
            # Randomly resample with replacement to reach max_samples
            additional_samples = np.random.choice(indices, max_samples - len(indices), replace=True)
            balanced_indices = indices + list(additional_samples)
        else:
            balanced_indices = indices
        
        # Shuffle the balanced indices for this class
        np.random.shuffle(balanced_indices)
        
        # Split into train and test
        split_index = int(len(balanced_indices) * train_test_split)
        train_indices.extend(balanced_indices[:split_index])
        test_indices.extend(balanced_indices[split_index:])
    
    # Sort the train and test indices because HD5
    train_indices.sort()
    test_indices.sort()

    return class_dict.keys(), np.vectorize(lambda x: x.decode())(barcodes), np.array(train_indices, dtype=int), np.array(test_indices, dtype=int)

if __name__=="__main__":
    from omegaconf import OmegaConf
    config = OmegaConf.load('resources/config.yaml')
    classes, barcodes, train_idx, test_idx = balance_classes_and_split(config.all_h5_fn)
