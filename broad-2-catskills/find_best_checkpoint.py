import os
from glob import glob

def find_best_checkpoint(checkpoint_dir):
    """Finds checkpoint with highest validation metric"""
    checkpoints = glob(os.path.join(checkpoint_dir, "*.ckpt"))
    if not checkpoints:
        return None
    
    # Extract metric from filenames and find max
    def extract_metric(filename):
        parts = filename.split("-")
        for part in parts:
            if part.startswith("val_hard_spearman="):
                return float(part.split("=")[1][:-5])  # Correctly extract metric value
        return float("-inf")  # Default to negative infinity if metric not found

    best_ckpt = max(checkpoints, key=extract_metric)
    return best_ckpt