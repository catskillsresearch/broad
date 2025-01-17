import os, luigi
from omegaconf import OmegaConf
import pandas as pd
from GenerateEmbeddingsEval import GenerateEmbeddingsEval
from CreateConfigFile import CreateConfigFile

class Infer(luigi.Task):
    data_file_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()
    name_data = luigi.Parameter()
    
    def requires(self):
        return GenerateEmbeddingsEval(data_file_path=self.data_file_path, model_directory_path=self.model_directory_path, name_data = self.name_data)
    
    def output(self):
        return luigi.LocalTarget(f"{self.model_directory_path}/{self.name_data}_predictions.csv")
    
    def run(self):
        predictions_fn = f"{self.model_directory_path}/{self.name_data}_predictions.csv"
        embeddings_fn = f"{self.model_directory_path}/processed_dataset_test/ST_data_emb/{self.name_data}.h5"
        from make_predictions import make_predictions
        make_predictions(self.data_file_path, self.model_directory_path, predictions_fn, embeddings_fn, self.name_data)

def infer(
    data_file_path: str,  # Path to a test dataset (in Zarr format) to perform inference on.
    model_directory_path: str):  # Path to save the trained model and results

    print("CRUNCH TEST CALL INFER", [data_file_path, model_directory_path])
    if 0:
        data_directory_path = os.path.dirname(data_file_path)
        luigi.build([CreateConfigFile(data_directory_path=data_directory_path,
                                      model_directory_path=model_directory_path)],
                    local_scheduler=True)

    name_data = os.path.splitext(os.path.basename(data_file_path))[0]
    print("INFER name_data=", name_data)
    task = Infer(data_file_path=data_file_path, model_directory_path=model_directory_path, name_data=name_data)

    from visualize_task_graph import generate_mermaid_rules
    generate_mermaid_rules(task, f'{model_directory_path}/infer.mmd')
    
    import multiprocessing
    total_cores = multiprocessing.cpu_count()
    total_cores = 1
    luigi.build([task], local_scheduler=True, workers = total_cores)

    predictions_fn = f'{model_directory_path}/{name_data}_predictions.csv'
    prediction = pd.read_csv(predictions_fn)
    print("RETURNING PREDICTION FOR", name_data, len(prediction))
    return prediction

if __name__=="__main__":
    cwd = os.getcwd()
    infer(f'{cwd}/data/UC1_I.zarr', f'{cwd}/resources')
