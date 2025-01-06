import os, luigi
from omegaconf import OmegaConf
import pandas as pd

class PreprocessData(luigi.Task):
    data_file_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()
    
    def output(self):
        config = OmegaConf.load(self.model_directory_path + '/config.yaml')
        config.name_data = os.path.splitext(os.path.basename(self.data_file_path))[0]
        return luigi.LocalTarget(f"{self.model_directory_path}/processed_dataset_test/patches/{config.name_data}.h5")
    
    def run(self):
        config = OmegaConf.load(self.model_directory_path + '/config.yaml')
        config.name_data = os.path.splitext(os.path.basename(self.data_file_path))[0]
        patch_save_dir = f"{self.model_directory_path}/processed_dataset_test/patches"
        os.makedirs(patch_save_dir, exist_ok=True)
        from preprocess_data import preprocess_data
        preprocess_data(self.data_file_path, patch_save_dir, config)

class GenerateEmbeddings(luigi.Task):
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

class MakePredictions(luigi.Task):
    data_file_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()
    
    def requires(self):
        return GenerateEmbeddings(data_file_path=self.data_file_path, model_directory_path=self.model_directory_path)
    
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

class Infer(luigi.Task):
    data_file_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()
    
    def requires(self):
        return MakePredictions(data_file_path=self.data_file_path, model_directory_path=self.model_directory_path)
    
    def output(self):
        return luigi.LocalTarget(self.input().path)
    
    def run(self):
        prediction = pd.read_csv(self.input().path)
        return prediction

def infer(
    data_file_path: str,  # Path to a test dataset (in Zarr format) to perform inference on.
    model_directory_path: str):  # Path to save the trained model and results
    root_task = Infer(data_file_path=data_file_path, model_directory_path=model_directory_path)

    if 0:
        from visualize_task_graph import generate_mermaid_rules
        generate_mermaid_rules(root_task, 'infer.mmd')

    luigi.build([root_task], local_scheduler=True)
    name_data = os.path.splitext(os.path.basename(data_file_path))[0]
    predictions_fn = f'{model_directory_path}/{name_data}_predictions.csv'
    prediction = pd.read_csv(predictions_fn)
    return prediction


if __name__=="__main__":
    infer('data/UC1_I.zarr', 'resources')
