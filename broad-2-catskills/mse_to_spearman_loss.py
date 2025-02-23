from mean_square_error import mean_square_error
from soft_spearman_proxy_loss import soft_spearman_proxy_loss
from smooth_transition import smooth_transition

def mse_to_spearman_loss(y_hat, y, gene_covariance, mse_threshold=0.3):
    mse = mean_square_error(y_hat, y, gene_covariance)
    spearman = soft_spearman_proxy_loss(y_hat, y, gene_covariance)
    weight = smooth_transition(mse, mse_threshold)
    return weight * mse + (1 - weight) * spearman
