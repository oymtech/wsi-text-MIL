import random
import numpy as np
import torch

# Set the random seed for reproducibility.
def seed_everything(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    
    if torch.cuda.is_available(): 
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

class EarlyStopping:
    """Early stops the training if validation metric doesn't improve after a given patience."""
    def __init__(self, warmup=5, patience=10, start_epoch=0, verbose=False, monitor='c_index'):
        """
        Args:
            warmup (int): Number of epochs to wait before starting early stopping check
            patience (int): How long to wait after last time validation metric improved.
                            Default: 15
            start_epoch (int): Earliest epoch possible for stopping
            verbose (bool): If True, prints a message for each validation metric improvement. 
                            Default: False
            monitor (str): Metric to monitor for early stopping. 'c_index' or 'loss'.
                          Default: 'c_index'
        """
        self.warmup = warmup
        self.patience = patience
        self.start_epoch = start_epoch
        self.verbose = verbose
        self.monitor = monitor  # 'c_index' or 'loss'
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.save_checkpoint = False
        
        # Initialize based on monitor type
        if monitor == 'c_index':
            self.best_score = -np.Inf  # cindex越大越好
        elif monitor == 'loss':
            self.best_score = np.Inf   # loss越小越好
        else:
            raise ValueError(f"Unknown monitor: {monitor}. Use 'c_index' or 'loss'.")

    def __call__(self, epoch, metric_value, begin):
        """
        Call the early stopping object with current epoch and metric value
        
        Args:
            epoch (int): Current training epoch
            metric_value (float): Current validation metric value (c_index or loss)
            begin (bool): Whether to start early stopping
        """
        self.save_checkpoint = False

        score = metric_value

        if epoch < self.warmup or not begin:
            pass
        elif self.best_score is None:
            self.best_score = score
            self.update_score(metric_value)
        elif self.monitor == 'c_index':
            # For c_index: higher is better
            if score < self.best_score + 1e-6:  # 考虑数值精度，cindex没有提升
                self.counter += 1
                print(f'[early-stopping] counter: {self.counter} out of {self.patience}')
                if self.counter >= self.patience and epoch > self.start_epoch:
                    self.early_stop = True
            else:  # cindex提升了
                self.best_score = score
                self.update_score(metric_value)
                self.counter = 0
        elif self.monitor == 'loss':
            # For loss: lower is better
            if score > self.best_score - 1e-6:  # 考虑数值精度，loss没有下降
                self.counter += 1
                print(f'[early-stopping] counter: {self.counter} out of {self.patience}')
                if self.counter >= self.patience and epoch > self.start_epoch:
                    self.early_stop = True
            else:  # loss下降了
                self.best_score = score
                self.update_score(metric_value)
                self.counter = 0

    def stop(self, **kws):
        """Check if training should be stopped"""
        return self.early_stop

    def save_ckpt(self, **kws):
        """Check if model checkpoint should be saved"""
        return self.save_checkpoint

    def update_score(self, metric_value):
        '''Saves model when validation metric improves.'''
        if self.monitor == 'c_index':
            if self.verbose:
                print(f'[early-stopping] validation cindex increased ({self.best_score:.6f} --> {metric_value:.6f}). Saving model ...')
        elif self.monitor == 'loss':
            if self.verbose:
                print(f'[early-stopping] validation loss decreased ({self.best_score:.6f} --> {metric_value:.6f}). Saving model ...')
        
        self.best_score = metric_value
        self.save_checkpoint = True
