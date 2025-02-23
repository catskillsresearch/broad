from soft_spearman_validation import soft_spearman_validation

def soft_spearman_validation_loss(y_hat, y, regularization_strength):
    return 1 - soft_spearman_validation(y_hat, y, regularization_strength)