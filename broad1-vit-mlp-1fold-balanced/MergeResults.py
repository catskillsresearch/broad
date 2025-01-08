import luigi, os
from omegaconf import OmegaConf
from BaseTask import BaseTask
from merge_results import merge_results
from ProcessSplit import ProcessSplit

class MergeResults(BaseTask):
    def requires(self):
        config = self.get_config()
        return {
            'splits': [ProcessSplit(model_directory_path=self.model_directory_path, fold=fold) for fold in range(config.n_fold)]
        }

    def output(self):
        config = self.get_config()
        return {
            'kfold': luigi.LocalTarget(os.path.join(config.results_dir, "results_kfold.json")),
            'dataset': luigi.LocalTarget(os.path.join(config.results_dir, "dataset_results.json"))
        }

    def run(self):
        config = self.get_config()
        merge_results(config)


