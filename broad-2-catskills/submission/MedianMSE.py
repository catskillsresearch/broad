import torch
import torchmetrics as tm

class MedianMSE(tm.Metric):
    def __init__(self):
        super().__init__()
        self.add_state("losses", default=torch.tensor([]), dist_reduce_fx="cat")
        
    def update(self, loss):
        # Ensure loss is 1D tensor before concatenation
        loss = loss.reshape(1) if loss.dim() == 0 else loss
        self.losses = torch.cat([self.losses, loss])

    def compute(self):
        return torch.median(self.losses) if self.losses.numel() > 0 else torch.tensor(float('nan'))