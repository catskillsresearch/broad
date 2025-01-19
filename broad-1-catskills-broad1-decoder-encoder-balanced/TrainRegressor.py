import luigi, os
from omegaconf import OmegaConf
from BaseTask import BaseTask
from GenerateEmbeddings import GenerateEmbeddings
from train_regressor import train_regressor

class TrainRegressor(BaseTask):

    data_directory_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()

    def requires(self):
        return[GenerateEmbeddings(data_directory_path=self.data_directory_path,
                                   model_directory_path=self.model_directory_path, trainTest=x) 
                for x in ['train', 'test']]

    def output(self):
        config = self.get_config()
        return {'performance': luigi.LocalTarget(config.regression_results),
                'model': luigi.LocalTarget(config.regression_model),
                'scaler': luigi.LocalTarget(config.regression_scaler)}

    def run(self):
        config = self.get_config()
        conf = OmegaConf.create(config)
        train_regressor(conf)

if __name__=="__main__":
    from get_paths import get_paths
    (data_directory_path, model_directory_path) = get_paths()
    tasks = [TrainRegressor(data_directory_path=data_directory_path,model_directory_path=model_directory_path)] # test
    from visualize_task_graph import generate_mermaid_rules
    generate_mermaid_rules(tasks[0], 'trainreg.mmd')
    luigi.build(tasks, local_scheduler=True)
