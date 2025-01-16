import luigi, os
from CreateConfigFile import CreateConfigFile
from TrainRegressor import TrainRegressor

def train(data_directory_path: str,     # Path to the input data directory
          model_directory_path: str):   # Path to save the trained model and results
    print("TRAINTRAINTRAIN")
    luigi.build([CreateConfigFile(data_directory_path=data_directory_path,
                                  model_directory_path=model_directory_path)],
                local_scheduler=True)
    return # offline training
    
    task = TrainRegressor(model_directory_path=model_directory_path)
   
    hostname = os.uname().nodename
    if hostname == 'catskills-Z390-AORUS-MASTER':
        from visualize_task_graph import generate_mermaid_rules
        generate_mermaid_rules(task, 'train.mmd')

    luigi.build([task], local_scheduler=True)

if __name__ == "__main__":
    cwd = os.getcwd()
    train(f'{cwd}/data', f'{cwd}/resources')

