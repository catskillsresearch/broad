import luigi, os
from omegaconf import OmegaConf
from BaseTask import BaseTask
from GenerateEmbeddings import GenerateEmbeddings
from CreateGeneList import CreateGeneList
from train_regressor import train_regressor

class TrainRegressor(BaseTask):

    def requires(self):
        return [GenerateEmbeddings(model_directory_path=self.model_directory_path, trainTest=x) for x in ['train', 'test']] + \
               [CreateGeneList(model_directory_path=self.model_directory_path)]

    def output(self):
        config = self.get_config()
        return {'performance': luigi.LocalTarget(config.regression_results),
                'model': luigi.LocalTarget(config.regression_model)}

    def run(self):
        config = self.get_config()
        conf = OmegaConf.create(config)
        train_regressor(conf)

if __name__=="__main__":
    tasks = [TrainRegressor(model_directory_path='resources')] # test
    from visualize_task_graph import generate_mermaid_rules
    generate_mermaid_rules(tasks[0], 'trainreg.mmd')
    luigi.build(tasks, local_scheduler=True)
