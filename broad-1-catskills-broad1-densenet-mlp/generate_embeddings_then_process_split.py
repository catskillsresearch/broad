from generate_embeddings import generate_embeddings
from process_split import process_split

def generate_embeddings_then_process_split(conf):
    generate_embeddings(conf)
    process_split(conf)
