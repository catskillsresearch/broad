import luigi, os
from omegaconf import OmegaConf
from BaseTask import BaseTask
from combine_h5_files import combine_h5_files
from PreprocessSpatialTranscriptomics import PreprocessSpatialTranscriptomics

class CombineH5Files(BaseTask):

    data_directory_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()

    def requires(self):
        config = self.get_config()
        return [PreprocessSpatialTranscriptomics(data_directory_path=self.data_directory_path,
                                                 model_directory_path=self.model_directory_path, name_data=name) 
                for name in config.list_ST_name_data]
        
    def output(self):
        config = self.get_config()
        return [luigi.LocalTarget(fn) for fn in [config.all_h5ad_fn, config.all_h5_fn]]

    def run(self):
        config = self.get_config()
        combine_h5_files(config)

if __name__=="__main__":
    from get_paths import get_paths
    (data_directory_path, model_directory_path) = get_paths()
    luigi.build([CombineH5Files(data_directory_path = data_directory_path,
                                model_directory_path=model_directory_path)], 
                local_scheduler=True) # test
