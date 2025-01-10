import luigi, os
from config_yaml_mk import config_yaml_mk

class CreateConfigFile(luigi.Task):
    data_directory_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()

    def output(self):
        return luigi.LocalTarget(os.path.join(self.model_directory_path, "config.yaml"))

    def run(self):
        config_yaml_mk(self.data_directory_path, self.model_directory_path)

if __name__ == "__main__":
    cwd = os.getcwd()
    (data_directory_path, model_directory_path) = (f'{cwd}/data', f'{cwd}/resources')  # test
    luigi.build([CreateConfigFile(data_directory_path=data_directory_path,
                                  model_directory_path=model_directory_path)], local_scheduler=True)