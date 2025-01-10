import os, luigi
from omegaconf import OmegaConf
import pandas as pd
from GenerateEmbeddingsEval import GenerateEmbeddingsEval

class Infer(luigi.Task):
    data_file_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()
    
    def requires(self):
        return GenerateEmbeddingsEval(data_file_path=self.data_file_path, model_directory_path=self.model_directory_path)
    
    def output(self):
        config = OmegaConf.load(self.model_directory_path + '/config.yaml')
        config.name_data = os.path.splitext(os.path.basename(self.data_file_path))[0]
        return luigi.LocalTarget(f"{self.model_directory_path}/{config.name_data}_predictions.csv")
    
    def run(self):
        config = OmegaConf.load(self.model_directory_path + '/config.yaml')
        config.name_data = os.path.splitext(os.path.basename(self.data_file_path))[0]
        predictions_fn = f"{self.model_directory_path}/{config.name_data}_predictions.csv"
        embeddings_fn = f"{self.model_directory_path}/processed_dataset_test/ST_data_emb/{config.name_data}.h5"
        from make_predictions import make_predictions
        make_predictions(self.data_file_path, self.model_directory_path, predictions_fn, embeddings_fn, config.name_data)

def infer(
    data_file_path: str,  # Path to a test dataset (in Zarr format) to perform inference on.
    model_directory_path: str):  # Path to save the trained model and results
    
    task = Infer(data_file_path=data_file_path, model_directory_path=model_directory_path)

    hostname = os.uname().nodename
    if hostname == 'catskills-Z390-AORUS-MASTER':
        from visualize_task_graph import generate_mermaid_rules
        generate_mermaid_rules(task, 'infer.mmd')

    luigi.build([task], local_scheduler=True)
    
    name_data = os.path.splitext(os.path.basename(data_file_path))[0]
    predictions_fn = f'{model_directory_path}/{name_data}_predictions.csv'
    prediction = pd.read_csv(predictions_fn)
    return prediction

if __name__=="__main__":
    cwd = os.getcwd()
    infer(f'{cwd}/data/UC1_I.zarr', f'{cwd}/resources')
