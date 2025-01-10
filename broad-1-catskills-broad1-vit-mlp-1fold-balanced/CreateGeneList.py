import luigi, os
from omegaconf import OmegaConf
from BaseTask import BaseTask
from genes_json_mk import genes_json_mk

class CreateGeneList(BaseTask):
    def output(self):
        config = self.get_config()
        return luigi.LocalTarget(os.path.join(config.dir_dataset, "var_genes.json"))

    def run(self):
        config = self.get_config()
        zarr_file = os.path.join(config.data_directory_path, f"{config.list_ST_name_data[0]}.zarr")
        os.makedirs(config.dir_dataset, exist_ok=True)
        genes_json_mk(config.dir_dataset, zarr_file)

if __name__ == "__main__":
    cwd = os.getcwd()
    model_directory_path = f'{cwd}/resources'  # test
    luigi.build([CreateGeneList(model_directory_path=model_directory_path)], local_scheduler=True)
