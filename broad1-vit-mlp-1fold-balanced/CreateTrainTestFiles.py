import luigi, os
from omegaconf import OmegaConf
from BaseTask import BaseTask
from create_train_test_split import create_train_test_split

class CreateTrainTestFiles(BaseTask):
    def requires(self):
        config = self.get_config()
        return CombineH5Files(model_directory_path='resources')

    def output(self):
        config = self.get_config()
        return [luigi.LocalTarget(fn) for fn in 
                [config.all_h5_balanced_train_fn,
                 config.all_h5_balanced_test_fn,
                 config.all_h5ad_balanced_train_fn,
                 config.all_h5ad_balanced_test_fn]]

    def run(self):
        config = self.get_config()
        create_train_test_split(config)

if __name__=="__main__":
    luigi.build([CreateTrainTestFiles(model_directory_path='resources')], local_scheduler=True)
