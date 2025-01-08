import luigi, os
from omegaconf import OmegaConf
from BaseTask import BaseTask
from CreateGeneList import CreateGeneList
from CreateCrossValidationSplits import CreateCrossValidationSplits
from generate_embeddings import generate_embeddings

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


