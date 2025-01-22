from balance_classes_and_split import balance_classes_and_split
from sample_h5_by_indices import sample_h5_by_indices
from filter_and_save_scanpy_with_duplicates import filter_and_save_scanpy_with_duplicates

def create_train_test_files(config):
    classes, barcodes, train_idx, test_idx = balance_classes_and_split(config.all_h5_fn)
    classes, barcodes, train_idx, test_idx, len(train_idx), len(test_idx)
    sample_h5_by_indices(config.all_h5_fn, config.all_h5_balanced_train_fn, train_idx)
    sample_h5_by_indices(config.all_h5_fn, config.all_h5_balanced_test_fn, test_idx)
    filter_and_save_scanpy_with_duplicates(config.all_h5ad_fn, barcodes, train_idx, config.all_h5ad_balanced_train_fn)
    filter_and_save_scanpy_with_duplicates(config.all_h5ad_fn, barcodes, test_idx, config.all_h5ad_balanced_test_fn)

if __name__=="__main__":
    from omegaconf import OmegaConf
    config = OmegaConf.load('resources/config.yaml')
    create_train_test_files(config)
