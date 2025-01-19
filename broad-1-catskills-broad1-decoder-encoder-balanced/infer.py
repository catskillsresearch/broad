import os, luigi
from Inference import Inference
from CreateConfigFile import CreateConfigFile
import pandas as pd

def infer(
    data_file_path: str,  # Path to a test dataset (in Zarr format) to perform inference on.
    model_directory_path: str):  # Path to save the trained model and results
    data_directory_path = os.path.dirname(data_file_path)
    luigi.build([CreateConfigFile(data_directory_path=data_directory_path,
                                  model_directory_path=model_directory_path)], local_scheduler=True)

    name_data = os.path.splitext(os.path.basename(data_file_path))[0]
    print("INFER name_data=", name_data)
    task = Inference(data_file_path=data_file_path,
                     data_directory_path=data_directory_path,
                     model_directory_path=model_directory_path,
                     name_data=name_data)

    from visualize_task_graph import generate_mermaid_rules
    generate_mermaid_rules(task, f'{model_directory_path}/infer.mmd')
    
    luigi.build([task], local_scheduler=True, workers = 1)
 
    predictions_fn = f'{model_directory_path}/{name_data}_predictions.csv'
    prediction = pd.read_csv(predictions_fn)
    print("RETURNING PREDICTION FOR", name_data, len(prediction))
    return prediction

if __name__=="__main__":
    cwd = os.getcwd()
    infer(f'{cwd}/data/UC1_I.zarr', f'{cwd}/resources')
