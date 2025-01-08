import luigi, os
from CreateConfigFile import CreateConfigFile
from MergeResults import MergeResults

def train(data_directory_path: str,     # Path to the input data directory
          model_directory_path: str):   # Path to save the trained model and results
    luigi.build([CreateConfigFile(data_directory_path=data_directory_path,
                                  model_directory_path=model_directory_path)],
                local_scheduler=True)
    root_task = MergeResults(model_directory_path=model_directory_path)

    hostname = os.uname().nodename
    if hostname == 'catskills-Z390-AORUS-MASTER':
        from visualize_task_graph import generate_mermaid_rules
        generate_mermaid_rules(root_task, 'infer.mmd')

    luigi.build([root_task], local_scheduler=True)

if __name__ == "__main__":
    cwd = os.getcwd()
    train(f'{cwd}/data', f'{cwd}/resources')

