import luigi, os
from config_yaml_mk import config_yaml_mk

class CreateConfigFile(luigi.Task):
    data_directory_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()

    def output(self):
        return luigi.LocalTarget(os.path.join(self.model_directory_path, "config.yaml"))

    def run(self):
        config_yaml_mk(self.data_directory_path, self.model_directory_path)
