import luigi, os
from omegaconf import OmegaConf
from BaseTask import BaseTask
from create_train_test_split import create_train_test_split
from PreprocessSpatialTranscriptomics import PreprocessSpatialTranscriptomics

class CreateTrainTestSplit(BaseTask):
    def requires(self):
        config = self.get_config()
        return {
            'preprocess': [PreprocessSpatialTranscriptomics(model_directory_path=self.model_directory_path, name_data=name) for name in config.list_ST_name_data]
        }

    def output(self):
        config = self.get_config()
        return {
            'train': [luigi.LocalTarget(os.path.join(config.splits_save_dir, f"train_{fold}.csv")) for fold in range(config.n_fold)],
            'test': [luigi.LocalTarget(os.path.join(config.splits_save_dir, f"test_{fold}.csv")) for fold in range(config.n_fold)]
        }

    def run(self):
        config = self.get_config()
        create_train_test_split(config)
