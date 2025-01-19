import os, luigi
from omegaconf import OmegaConf
import pandas as pd
from GenerateEmbeddingsEval import GenerateEmbeddingsEval

class Inference(luigi.Task):
    data_file_path = luigi.Parameter()
    data_directory_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()
    name_data = luigi.Parameter()
    
    def requires(self):
        return GenerateEmbeddingsEval(data_file_path=self.data_file_path, 
                                     data_directory_path=self.data_directory_path, 
                                     model_directory_path=self.model_directory_path, 
                                     name_data = self.name_data)
    
    def output(self):
        return luigi.LocalTarget(f"{self.model_directory_path}/{self.name_data}_predictions.csv")
    
    def run(self):
        predictions_fn = f"{self.model_directory_path}/{self.name_data}_predictions.csv"
        embeddings_fn = f"{self.model_directory_path}/processed_dataset_test/ST_data_emb/{self.name_data}.h5"
        from make_predictions import make_predictions
        make_predictions(self.data_file_path, self.model_directory_path, predictions_fn, embeddings_fn, self.name_data)

if __name__=="__main__":
    import sys
    import pandas as pd

    data_file_path, model_directory_path = sys.argv[1:3]
    data_directory_path = os.path.dirname(data_file_path)
    name_data = os.path.splitext(os.path.basename(data_file_path))[0]
    print("INFER name_data=", name_data)
    task = Inference(data_file_path=data_file_path,
                     data_directory_path=data_directory_path,
                     model_directory_path=model_directory_path,
                     name_data=name_data)

    from visualize_task_graph import generate_mermaid_rules
    generate_mermaid_rules(task, f'{model_directory_path}/infer.mmd')
    luigi.build([task], local_scheduler=True, workers = 1)
