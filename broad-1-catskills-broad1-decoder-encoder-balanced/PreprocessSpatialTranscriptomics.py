import luigi, os
from omegaconf import OmegaConf
from preprocess_spatial_transcriptomics import preprocess_spatial_transcriptomics
from BaseTask import BaseTask
from CreateConfigFile import CreateConfigFile
               
class PreprocessSpatialTranscriptomics(BaseTask):
    name_data = luigi.Parameter()
    data_directory_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()

    def requires(self):
         return CreateConfigFile(data_directory_path=self.data_directory_path,
                                 model_directory_path=self.model_directory_path)
    
    def output(self):
        config = self.get_config()
        return {
            'adata': luigi.LocalTarget(f'{config.dir_dataset}/adata/{self.name_data}.h5ad'),
            'patches': luigi.LocalTarget(f'{config.dir_dataset}/patches/{self.name_data}.h5')
        }

    def run(self):
        config = self.get_config()
        conf = OmegaConf.create(config)
        conf.zarr_file = f"{conf.data_directory_path}/{self.name_data}.zarr"
        conf.viz_file = f'{conf.dir_dataset}/patches/{self.name_data}_viz.png' if conf.show_extracted_images else None
        conf.adata_dir = f'{conf.dir_dataset}/adata'
        conf.patches_dir = f'{conf.dir_dataset}/patches'
        conf.name_data = self.name_data
        conf.adata_file = self.output()['adata'].path
        conf.patches_file = self.output()['patches'].path
        preprocess_spatial_transcriptomics(conf)

if __name__=="__main__":

    from get_paths import get_paths
    (data_directory_path, model_directory_path) = get_paths()
    config = OmegaConf.load('resources/config.yaml')
    tasks = [PreprocessSpatialTranscriptomics(data_directory_path=data_directory_path,model_directory_path=model_directory_path, name_data=name) 
             for name in config.list_ST_name_data]
    import multiprocessing
    total_cores = multiprocessing.cpu_count()
    luigi.build(tasks, local_scheduler=True, workers = total_cores)