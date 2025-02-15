class RegularizationScheduler:
    def __init__(self, total_epochs, initial_strength=1.0, final_strength=0.1):
        self.total_epochs = total_epochs
        self.initial = initial_strength
        self.final = final_strength
        self.current_step = 0 # Track across multiple trainings
    
    def get_strength(self):
        alpha = min(self.current_step / self.total_epochs, 1.0)
        return self.initial * (1 - alpha) + self.final * alpha
    
    def step(self):
        self.current_step += 1