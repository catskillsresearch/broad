import matplotlib.pyplot as plt

def pca_viz(Y_pca, Yhat_pca, epoch, loss):
    # Plot the ground truth and predicted values in the reduced space
    plt.figure(figsize=(10, 6))
    plt.scatter(Y_pca[:, 0], Y_pca[:, 1], color='blue', label='Ground Truth (Y)', alpha=0.7, s=1)
    plt.scatter(Yhat_pca[:, 0], Yhat_pca[:, 1], color='red', label='Predicted (Yhat)', alpha=0.7, s=1)
    plt.title(f'Epoch {epoch}: Training progress in PCA space, loss {loss:0.6f}')
    plt.xlabel('PC 1')
    plt.ylabel('PC 2')
    plt.legend()
    plt.grid(True)
    plt.show()