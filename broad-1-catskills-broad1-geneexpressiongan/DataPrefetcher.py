import torch
from post_collate_fn import post_collate_fn

class DataPrefetcher:
    def __init__(self, loader, device):
        self.loader = iter(loader)
        self.device = device
        self.stream = torch.cuda.Stream()
        self.preload()

    def preload(self):
        try:
            self.next_batch = next(self.loader)
        except StopIteration:
            self.next_batch = None
            return
        with torch.cuda.stream(self.stream):
            self.next_batch = post_collate_fn(self.next_batch)
            self.next_batch = {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v 
                               for k, v in self.next_batch.items()}

    def next(self):
        torch.cuda.current_stream().wait_stream(self.stream)
        batch = self.next_batch
        self.preload()
        return batch