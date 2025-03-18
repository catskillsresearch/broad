import math

class RegularizationScheduler:
    def __init__(self, total_epochs, initial_strength=0.04, final_strength=0.005):
        self.total_epochs = total_epochs
        self.initial = initial_strength
        self.final = final_strength
        self.current_step = 0
        
    def get_strength(self):
        # Exponential decay from initial to final strength
        decay_progress = self.current_step / self.total_epochs
        return self.initial * math.exp(-3.0 * decay_progress) + self.final * (1 - math.exp(-3.0 * decay_progress))
        
    def step(self):
        self.current_step += 1
