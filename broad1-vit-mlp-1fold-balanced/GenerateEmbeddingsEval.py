import os, luigi
from omegaconf import OmegaConf
import pandas as pd
from PreprocessData import PreprocessData

class GenerateEmbeddingsEval(luigi.Task):
    data_file_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()
    
    def requires(self):
        return PreprocessData(data_file_path=self.data_file_path, model_directory_path=self.model_directory_path)
    
    def output(self):
        config = OmegaConf.load(self.model_directory_path + '/config.yaml')
        config.name_data = os.path.splitext(os.path.basename(self.data_file_path))[0]
        return luigi.LocalTarget(f"{self.model_directory_path}/processed_dataset_test/ST_data_emb/{config.name_data}.h5")
    
    def run(self):
        config = OmegaConf.load(self.model_directory_path + '/config.yaml')
        config.name_data = os.path.splitext(os.path.basename(self.data_file_path))[0]
        input = OmegaConf.create({
            'patches': f"{self.model_directory_path}/processed_dataset_test/patches/{config.name_data}.h5",
            'weights_file': config["weights_root"]
        })
        output = OmegaConf.create({
            'embeddings': f"{self.model_directory_path}/processed_dataset_test/ST_data_emb/{config.name_data}.h5"
        })
        params = OmegaConf.create({'output_dir': f"{self.model_directory_path}/processed_dataset_test/ST_data_emb"})
        os.makedirs(params.output_dir, exist_ok=True)
        from generate_embeddings_eval import generate_embeddings_eval
        generate_embeddings_eval(input, output, config)

if __name__=="__main__":
    config = OmegaConf.load('resources/config.yaml')
    tasks = [PreprocessSpatialTranscriptomics(model_directory_path=config.model_directory_path, name_data=name) 
             for name in config.list_ST_name_data]
    luigi.build(tasks, local_scheduler=True)