from lightning.pytorch.callbacks import EarlyStopping
import torch

class ResetEarlyStopping(EarlyStopping):
    def __init__(self, *args, **kwargs):
        # Remove hardcoded monitor and set default parameters
        kwargs.setdefault("monitor", "val_test_discrepancy")
        kwargs.setdefault("patience", 15)
        kwargs.setdefault("min_delta", 0.005)
        kwargs.setdefault("mode", "min")
        kwargs.setdefault("verbose", True)
        
        super().__init__(*args, **kwargs)

    def on_validation_end(self, trainer, pl_module):
        """Track discrepancy between validation and test metrics"""
        val_loss = trainer.callback_metrics.get("val_loss")
        test_loss = trainer.callback_metrics.get("test_loss")
        
        if val_loss is not None and test_loss is not None:
            discrepancy = torch.abs(val_loss - test_loss)
            pl_module.log("val_test_discrepancy", discrepancy)
            
            current_score = discrepancy.item()
            if self.current_score - self.best_score > self.min_delta:
                self.wait_count = 0
            else:
                self.wait_count += 1

            if self.wait_count >= self.patience:
                self.stopped_epoch = trainer.current_epoch
                trainer.should_stop = True
