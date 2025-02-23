import torch

def smooth_transition(x, threshold, sharpness=20):
    return 1 / (1 + torch.exp(-sharpness * (x - threshold)))
