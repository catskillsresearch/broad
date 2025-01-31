import luigi, logging, multiprocessing, warnings
from TrainAutoencoder import TrainAutoencoder
from CreateConfigFile import CreateConfigFile
from anndata import ImplicitModificationWarning

def train(data_directory_path: str,     # Path to the input data directory
          model_directory_path: str):   # Path to save the trained model and results

    luigi.build([CreateConfigFile(data_directory_path=data_directory_path,
                                  model_directory_path=model_directory_path)], local_scheduler=True)
    return # train offline
    
    task = TrainAutoencoder(data_directory_path=data_directory_path, model_directory_path=model_directory_path)
    from visualize_task_graph import generate_mermaid_rules
    generate_mermaid_rules(task, f'{model_directory_path}/train.mmd')
    logging.getLogger('luigi-interface').setLevel(logging.INFO)
    warnings.filterwarnings("ignore", category=ImplicitModificationWarning)
    total_cores = min(9, multiprocessing.cpu_count())
    luigi.build([task], local_scheduler=True, workers = total_cores)

if __name__ == "__main__":
    from get_paths import get_paths
    (data_directory_path, model_directory_path) = get_paths()
    train(data_directory_path, model_directory_path)
