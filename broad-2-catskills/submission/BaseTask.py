import luigi, os
from omegaconf import OmegaConf

class BaseTask(luigi.Task):
    model_directory_path = luigi.Parameter()

    def get_config(self):
        config_path = os.path.join(self.model_directory_path, "config.yaml")
        return OmegaConf.load(config_path)
