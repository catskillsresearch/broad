import os, shutil

def rule_copy_weights(config):
    if not os.path.exists(config.weights_root):
        shutil.copy(config.weights_src, config.weights_root)
