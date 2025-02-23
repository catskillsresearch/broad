from soft_spearman_proxy import soft_spearman_proxy

def soft_spearman_proxy_loss(y_hat, y, gene_covariance):
    return 1-soft_spearman_proxy(y_hat, y)
