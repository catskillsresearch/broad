class REXScheduler:
    def __init__(self, optimizer, initial_lr, final_lr, total_steps):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.final_lr = final_lr
        self.total_steps = total_steps
        self.current_step = 0

    def step(self):
        self.current_step += 1
        progress = self.current_step / self.total_steps
        lr = self.initial_lr * (self.final_lr / self.initial_lr) ** progress
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def get_last_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]