import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from AnyDecoder import AnyDecoder
from compute_metrics import compute_metrics

def train_test_reg(X_train, X_test, y_train, y_test,
                   max_iter=3000, random_state=0, genes=None, alpha=None, method='ridge'):
    """ Train a regression model and evaluate its performance on test data """

    # Set random seed for reproducibility
    torch.manual_seed(random_state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Standardize the input features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Initialize and train the MLP model
    input_dim = X_train.shape[1]
    output_dim = y_train.shape[1]
    model_name = 'resnet'
    reg = AnyDecoder(input_dim=input_dim, output_dim=output_dim, model_name=model_name)
    max_iter = 10
    reg.fit(X_train_scaled, y_train, max_iter)

    # Make predictions on the test data
    preds_all = reg.predict(X_test_scaled)
    preds_all = preds_all.to("cpu").float().numpy()

    # Compute the evaluation metrics using the test data and predictions
    results = compute_metrics(y_test, preds_all, genes=genes)

    return reg, results, scalar
