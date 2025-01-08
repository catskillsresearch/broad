import luigi, os
from omegaconf import OmegaConf
from BaseTask import BaseTask
from GenerateEmbeddings import GenerateEmbeddings
from process_split import process_split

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
