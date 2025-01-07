import luigi
import os
from omegaconf import OmegaConf
from config_yaml_mk import config_yaml_mk
from preprocess_spatial_transcriptomics import preprocess_spatial_transcriptomics
from genes_json_mk import genes_json_mk
from create_cross_validation_splits import create_cross_validation_splits
from generate_embeddings import generate_embeddings
from process_split import process_split
from merge_results import merge_results

import shutil

class CreateConfigFile(luigi.Task):
    data_directory_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()

    def output(self):
        return luigi.LocalTarget(os.path.join(self.model_directory_path, "config.yaml"))

    def run(self):
        config_yaml_mk(self.data_directory_path, self.model_directory_path)

class BaseTask(luigi.Task):
    model_directory_path = luigi.Parameter()

    def get_config(self):
        config_path = os.path.join(self.model_directory_path, "config.yaml")
        return OmegaConf.load(config_path)

class PreprocessSpatialTranscriptomics(BaseTask):
    name_data = luigi.Parameter()

    def output(self):
        config = self.get_config()
        return {
            'adata': luigi.LocalTarget(f'{config.dir_dataset}/adata/{self.name_data}.h5ad'),
            'patches': luigi.LocalTarget(f'{config.dir_dataset}/patches/{self.name_data}.h5')
        }

    def run(self):
        config = self.get_config()
        conf = OmegaConf.create(config)
        conf.zarr_file = f"{conf.data_directory_path}/{self.name_data}.zarr"
        conf.viz_file = f'{conf.dir_dataset}/patches/{self.name_data}_viz.png' if conf.show_extracted_images else None
        conf.adata_dir = f'{conf.dir_dataset}/adata'
        conf.patches_dir = f'{conf.dir_dataset}/patches'
        conf.name_data = self.name_data
        conf.adata_file = self.output()['adata'].path
        conf.patches_file = self.output()['patches'].path
        preprocess_spatial_transcriptomics(conf)

class CreateGeneList(BaseTask):
    def output(self):
        config = self.get_config()
        return luigi.LocalTarget(os.path.join(config.dir_dataset, "var_genes.json"))

    def run(self):
        config = self.get_config()
        zarr_file = os.path.join(config.data_directory_path, f"{config.list_ST_name_data[0]}.zarr")
        os.makedirs(config.dir_dataset, exist_ok=True)
        genes_json_mk(config.dir_dataset, zarr_file)

class CreateCrossValidationSplits(BaseTask):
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
        create_cross_validation_splits(config)

class GenerateEmbeddings(BaseTask):
    fold = luigi.IntParameter()

    def requires(self):
        return {
            'gene_list': CreateGeneList(model_directory_path=self.model_directory_path),
            'cv_splits': CreateCrossValidationSplits(model_directory_path=self.model_directory_path)
        }

    def output(self):
        config = self.get_config()
        return {
            'train': luigi.LocalTarget(f"{config.embed_dataroot}/train_{self.fold}"),
            'test': luigi.LocalTarget(f"{config.embed_dataroot}/test_{self.fold}")
        }

    def run(self):
        config = self.get_config()
        conf = OmegaConf.create(config)
        conf.fold = self.fold
        conf.weights = conf.weights_root
        conf.train_split = f"{conf.splits_save_dir}/train_{self.fold}.csv"
        conf.test_split = f"{conf.splits_save_dir}/test_{self.fold}.csv"
        conf.train_embeddings = self.output()['train'].path
        conf.test_embeddings = self.output()['test'].path
        conf.gene_list = f"{config.dir_dataset}/var_genes.json"
        generate_embeddings(conf)

class ProcessSplit(BaseTask):
    fold = luigi.IntParameter()

    def requires(self):
        return GenerateEmbeddings(model_directory_path=self.model_directory_path, fold=self.fold)

    def output(self):
        config = self.get_config()
        return luigi.LocalTarget(f"{config.results_dir}/split{self.fold}/results.json")

    def run(self):
        config = self.get_config()
        conf = OmegaConf.create(config)
        conf.fold = self.fold
        conf.weights = conf.weights_root
        conf.train_split = f"{conf.splits_save_dir}/train_{self.fold}.csv"
        conf.test_split = f"{conf.splits_save_dir}/test_{self.fold}.csv"
        conf.train_embeddings = self.input()['train'].path
        conf.test_embeddings = self.input()['test'].path
        conf.gene_list = f"{config.dir_dataset}/var_genes.json"
        conf.model = f"{config.results_dir}/split{self.fold}/model_{config.method}.pkl"
        conf.results = self.output().path
        conf.summary = f"{config.results_dir}/split{self.fold}/summary.json"
        process_split(conf)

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

class Train(luigi.WrapperTask):
    model_directory_path = luigi.Parameter()

    def requires(self):
        return MergeResults(model_directory_path=self.model_directory_path)

    def output(self):
        return self.input()

    def run(self):
        pass

def train(data_directory_path: str,     # Path to the input data directory
          model_directory_path: str):   # Path to save the trained model and results
    luigi.build([CreateConfigFile(data_directory_path=data_directory_path,
                                  model_directory_path=model_directory_path)],
                local_scheduler=True)
    root_task = Train(model_directory_path=model_directory_path)

    if 0:
        from visualize_task_graph import generate_mermaid_rules
        generate_mermaid_rules(root_task, 'infer.mmd')

    luigi.build([root_task], local_scheduler=True)

if __name__ == "__main__":
    train('/home/catskills/Desktop/broad/broad-1-catskills-broad1-vit-mlp/data', '/home/catskills/Desktop/broad/broad-1-catskills-broad1-vit-mlp/resources')

