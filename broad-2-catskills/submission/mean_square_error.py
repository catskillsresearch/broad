from torch import nn

def mean_square_error(y_hat, y, gene_covariance):
    return nn.functional.mse_loss(y_hat, y)
