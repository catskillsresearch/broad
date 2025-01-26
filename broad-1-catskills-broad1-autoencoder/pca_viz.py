import matplotlib.pyplot as plt

def pca_viz(Y_pca, Yhat_pca, epoch, rho, loss, mse):
    # Plot the ground truth and predicted values in the reduced space
    plt.figure(figsize=(12, 4))
    plt.scatter(Y_pca[:, 0], Y_pca[:, 1], color='blue', label='Ground Truth (Y)', alpha=0.7, s=1)
    plt.scatter(Yhat_pca[:, 0], Yhat_pca[:, 1], color='red', label='Predicted (Yhat)', alpha=0.7, s=2)
    plt.title(f'Epoch {epoch}: Training progress (PCA).  Loss {loss:0.6f}: correlation {rho:0.6f}, mse {mse:0.6f}')
    plt.xlabel('PC 1')
    plt.ylabel('PC 2')
    plt.legend()
    plt.grid(True)
    plt.show()
    print("Y_pca", len(Y_pca), "Yhat_pca", len(Yhat_pca))