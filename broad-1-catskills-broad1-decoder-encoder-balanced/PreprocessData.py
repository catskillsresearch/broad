import os, luigi
from omegaconf import OmegaConf
import pandas as pd
from TrainRegressor import TrainRegressor

class PreprocessData(luigi.Task):
    data_file_path = luigi.Parameter()
    data_directory_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()
    name_data = luigi.Parameter()

    def requires(self):
        return TrainRegressor(data_directory_path=self.data_directory_path,
                              model_directory_path=self.model_directory_path)
        
    def output(self):
        config = OmegaConf.load(self.model_directory_path + '/config.yaml')
        return luigi.LocalTarget(f"{self.model_directory_path}/processed_dataset_test/patches/{self.name_data}.h5")
    
    def run(self):
        config = OmegaConf.load(self.model_directory_path + '/config.yaml')
        patch_save_dir = f"{self.model_directory_path}/processed_dataset_test/patches"
        os.makedirs(patch_save_dir, exist_ok=True)
        from preprocess_data import preprocess_data
        config.name_data = self.name_data
        preprocess_data(self.data_file_path, patch_save_dir, config)
        
if __name__=="__main__":


    config = OmegaConf.load('resources/config.yaml')
    name_data = 'UC1_I'
    task = PreprocessData(data_file_path = f'{config.data_directory_path}/{name_data}.zarr',
                            model_directory_path=config.model_directory_path, 
                            name_data=name_data)
    luigi.build([task], local_scheduler=True, workers = 1)
    