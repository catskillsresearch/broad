import luigi
from TrainRegressor import TrainRegressor
from CreateConfigFile import CreateConfigFile

def train(data_directory_path: str,     # Path to the input data directory
          model_directory_path: str):   # Path to save the trained model and results

    return # put train in the infer chain

    luigi.build([CreateConfigFile(data_directory_path=data_directory_path,
                                  model_directory_path=model_directory_path)], local_scheduler=True)
    
    task = TrainRegressor(data_directory_path=data_directory_path, model_directory_path=model_directory_path)

    from visualize_task_graph import generate_mermaid_rules
    generate_mermaid_rules(task, f'{model_directory_path}/train.mmd')

    import multiprocessing
    total_cores = multiprocessing.cpu_count()
    total_cores = 1
    luigi.build([task], local_scheduler=True, workers = total_cores)

if __name__ == "__main__":
    from get_paths import get_paths
    (data_directory_path, model_directory_path) = get_paths()
    train(data_directory_path, model_directory_path)
