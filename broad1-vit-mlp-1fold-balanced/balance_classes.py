import h5py
import numpy as np
from collections import defaultdict

def balance_classes(input_file, output_file, chunk_size=10000):
    with h5py.File(input_file, 'r') as f_in, h5py.File(output_file, 'w') as f_out:
        total_samples = f_in['barcode'].shape[0]
        
        # First pass: count samples per class
        class_counts = defaultdict(int)
        for i in range(0, total_samples, chunk_size):
            chunk_barcodes = f_in['barcode'][i:i+chunk_size, 0]
            for barcode in chunk_barcodes:
                class_name = '_'.join(barcode.decode('utf-8').split('_')[:2])
                class_counts[class_name] += 1
        
        max_class_size = max(class_counts.values())
        
        # Create datasets in the output file
        f_out.create_dataset('barcode', shape=(0, 1), maxshape=(None, 1), dtype=f_in['barcode'].dtype)
        f_out.create_dataset('coords', shape=(0,) + f_in['coords'].shape[1:], maxshape=(None,) + f_in['coords'].shape[1:], dtype=f_in['coords'].dtype)
        f_out.create_dataset('img', shape=(0,) + f_in['img'].shape[1:], maxshape=(None,) + f_in['img'].shape[1:], dtype=f_in['img'].dtype)
        
        # Second pass: balance classes
        class_samples = defaultdict(list)
        for i in range(0, total_samples, chunk_size):
            chunk_barcodes = f_in['barcode'][i:i+chunk_size, 0]
            chunk_coords = f_in['coords'][i:i+chunk_size]
            chunk_imgs = f_in['img'][i:i+chunk_size]
            
            for j, barcode in enumerate(chunk_barcodes):
                class_name = '_'.join(barcode.decode('utf-8').split('_')[:2])
                if len(class_samples[class_name]) < max_class_size:
                    class_samples[class_name].append((barcode, chunk_coords[j], chunk_imgs[j]))
                else:
                    # If we have enough samples, randomly replace an existing sample
                    if np.random.random() < len(class_samples[class_name]) / (i + j + 1):
                        replace_idx = np.random.randint(0, len(class_samples[class_name]))
                        class_samples[class_name][replace_idx] = (barcode, chunk_coords[j], chunk_imgs[j])
            
            # Write balanced samples to output file
            for class_name, samples in list(class_samples.items()):
                while len(samples) >= chunk_size:
                    batch = samples[:chunk_size]
                    class_samples[class_name] = samples[chunk_size:]
                    
                    batch_barcodes, batch_coords, batch_imgs = zip(*batch)
                    
                    current_size = f_out['barcode'].shape[0]
                    new_size = current_size + len(batch_barcodes)
                    
                    f_out['barcode'].resize((new_size, 1))
                    f_out['coords'].resize((new_size,) + f_out['coords'].shape[1:])
                    f_out['img'].resize((new_size,) + f_out['img'].shape[1:])
                    
                    f_out['barcode'][current_size:new_size, 0] = batch_barcodes
                    f_out['coords'][current_size:new_size] = batch_coords
                    f_out['img'][current_size:new_size] = batch_imgs
        
        # Write remaining samples
        remaining_samples = [sample for samples in class_samples.values() for sample in samples]
        if remaining_samples:
            batch_barcodes, batch_coords, batch_imgs = zip(*remaining_samples)
            
            current_size = f_out['barcode'].shape[0]
            new_size = current_size + len(batch_barcodes)
            
            f_out['barcode'].resize((new_size, 1))
            f_out['coords'].resize((new_size,) + f_out['coords'].shape[1:])
            f_out['img'].resize((new_size,) + f_out['img'].shape[1:])
            
            f_out['barcode'][current_size:new_size, 0] = batch_barcodes
            f_out['coords'][current_size:new_size] = batch_coords
            f_out['img'][current_size:new_size] = batch_imgs

    print(f"Balanced dataset saved to {output_file}")
    return f_out['barcode'].shape[0]

