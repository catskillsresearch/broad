from mean_square_error import mean_square_error
from soft_spearman_validation_loss import soft_spearman_validation_loss
from smooth_transition import smooth_transition

def mse_to_spearman_loss(y_hat, y, gene_covariance, mse_threshold, regularization_strength):
    mse = mean_square_error(y_hat, y, gene_covariance)
    spearman = soft_spearman_validation_loss(y_hat, y, regularization_strength)
    weight = smooth_transition(mse, mse_threshold)
    return weight * mse + (1 - weight) * spearman
