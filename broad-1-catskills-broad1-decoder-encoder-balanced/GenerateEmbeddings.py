import luigi, os
from omegaconf import OmegaConf
from BaseTask import BaseTask
from CreateGeneList import CreateGeneList
from CreateTrainTestFiles import CreateTrainTestFiles
from generate_embeddings import generate_embeddings

class GenerateEmbeddings(BaseTask):
    trainTest = luigi.Parameter()
    data_directory_path = luigi.Parameter()
    model_directory_path = luigi.Parameter()

    def requires(self):
        return {
            'gene_list': CreateGeneList(data_directory_path=self.data_directory_path,
                                        model_directory_path=self.model_directory_path),
            'h5_file': CreateTrainTestFiles(data_directory_path=self.data_directory_path,
                                            model_directory_path=self.model_directory_path)
        }

    def output(self):
        config = self.get_config()
        is_train = self.trainTest == 'train'
        fn = config.all_h5_balanced_train_embed_fn if is_train else config.all_h5_balanced_test_embed_fn
        return luigi.LocalTarget(fn)
 
    def run(self):
        config = self.get_config()
        is_train = self.trainTest == 'train'
        h5_file = self.input()['h5_file']['train_h5' if is_train else 'test_h5'].path
        embed_file = self.output().path
        generate_embeddings(config, h5_file, embed_file, self.trainTest)

if __name__=="__main__":
    dir = os.getcwd()
    tasks = [GenerateEmbeddings(model_directory_path=f'{dir}/resources', trainTest=x) for x in ['train', 'test']]
    from visualize_task_graph import generate_mermaid_rules
    generate_mermaid_rules(tasks[0], 'genemb.mmd')
    luigi.build(tasks, local_scheduler=True)
