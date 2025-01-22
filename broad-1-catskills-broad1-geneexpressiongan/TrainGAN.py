import luigi, os
from omegaconf import OmegaConf
from BaseTask import BaseTask
from train_gan import train_gan
from visualize_task_graph import generate_mermaid_rules
from CreateGeneList import CreateGeneList
from CreateTrainTestFiles import CreateTrainTestFiles

class TrainGAN(BaseTask):

    data_directory_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()

    def requires(self):
        return {
            'gene_list': CreateGeneList(data_directory_path=self.data_directory_path,
                                        model_directory_path=self.model_directory_path),
            'h5_file': CreateTrainTestFiles(data_directory_path=self.data_directory_path,
                                            model_directory_path=self.model_directory_path)
        }

    def output(self):
        config = self.get_config()
        return {'performance': luigi.LocalTarget(config.regression_results),
                'model': luigi.LocalTarget(config.regression_model),
                'scaler': luigi.LocalTarget(config.regression_scaler)}

    def run(self):
        config = self.get_config()
        conf = OmegaConf.create(config)
        train_gan(conf)

if __name__=="__main__":
    from get_paths import get_paths
    (data_directory_path, model_directory_path) = get_paths()
    tasks = [TrainGAN(data_directory_path=data_directory_path,model_directory_path=model_directory_path)]
    generate_mermaid_rules(tasks[0], 'trainreg.mmd')
    luigi.build(tasks, local_scheduler=True)
