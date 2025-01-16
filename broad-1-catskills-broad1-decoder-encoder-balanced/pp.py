from omegaconf import OmegaConf

def pp(conf):
    print(OmegaConf.to_yaml(conf))