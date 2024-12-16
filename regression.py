## Regression Functions

"""
This section defines functions for training a regression model and evaluating its performance.

* **`compute_metrics`**: Computes evaluation metrics, including L2 error, R² score and Pearson correlation for each target/gene.
* **`train_test_reg`**: Trains a regression model (default: Ridge regression) using the provided embedding vector train data and evaluates it on test data.

All regression models and metric results are saved in `./resources/processed_dataset/ST_pred_results` -- check it out!

Official challenge metric: L2 mean error (`l2_errors_mean`)

"""

import warnings
import pandas as pd
from scipy.stats import pearsonr, ConstantInputWarning
import numpy as np

def compute_metrics(y_test, preds_all, genes=None):
    """
    Computes metrics L2 errors R2 scores and Pearson correlations for each target/gene.

    :param y_test: Ground truth values (numpy array of shape [n_samples, n_targets]).
    :param preds_all: Predictions for all targets (numpy array of shape [n_samples, n_targets]).
    :param genes: Optional list of gene names corresponding to targets.
    :return: A dictionary containing metrics.
    """

    errors = []
    r2_scores = []
    pearson_corrs = []
    pearson_genes = []

    for i, target in enumerate(range(y_test.shape[1])):
        preds = preds_all[:, target]
        target_vals = y_test[:, target]

        # Compute L2 error
        l2_error = float(np.mean((preds - target_vals) ** 2))

        # Compute R2 score
        total_variance = np.sum((target_vals - np.mean(target_vals)) ** 2)
        if total_variance == 0:
            r2_score = 0.0
        else:
            r2_score = float(1 - np.sum((target_vals - preds) ** 2) / total_variance)

        # Compute Pearson correlation
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=ConstantInputWarning)
            try:
                pearson_corr, _ = pearsonr(target_vals, preds)
                pearson_corr = pearson_corr if not np.isnan(pearson_corr) else 0.0
            except ConstantInputWarning:
                pearson_corr = 0.0

        errors.append(l2_error)
        r2_scores.append(r2_score)
        pearson_corrs.append(pearson_corr)

        # Record gene-specific Pearson correlation
        if genes is not None:
            pearson_genes.append({
                'name': genes[i],
                'pearson_corr': pearson_corr
            })

    # Compile results
    results = {
        'pearson_mean': float(np.mean(pearson_corrs)),
        'l2_errors_mean': float(np.mean(errors)),
        'r2_scores_mean': float(np.mean(r2_scores)),
        'l2_errors': list(errors),
        'r2_scores': list(r2_scores),
        'pearson_corrs': pearson_genes if genes is not None else list(pearson_corrs),
        'pearson_std': float(np.std(pearson_corrs)),
        'l2_error_q1': float(np.percentile(errors, 25)),
        'l2_error_q2': float(np.median(errors)),
        'l2_error_q3': float(np.percentile(errors, 75)),
        'r2_score_q1': float(np.percentile(r2_scores, 25)),
        'r2_score_q2': float(np.median(r2_scores)),
        'r2_score_q3': float(np.percentile(r2_scores, 75)),
    }

    return results

from sklearn.linear_model import Ridge  # Regression model

def train_test_reg(X_train, X_test, y_train, y_test,
                   max_iter=1000, random_state=0, genes=None, alpha=None, method='ridge'):
    """ Train a regression model and evaluate its performance on test data """

    if method == 'ridge':
        # If alpha is not provided, compute it based on the input dimensions
        alpha = 100 / (X_train.shape[1] * y_train.shape[1])

        print(f"Ridge: using alpha: {alpha}")
        # Initialize Ridge regression model
        reg = Ridge(solver='lsqr',
                    alpha=alpha,
                    random_state=random_state,
                    fit_intercept=False,
                    max_iter=max_iter)
        # Fit the model on the training data
        reg.fit(X_train, y_train)

        # Make predictions on the test data
        preds_all = reg.predict(X_test)

    # You can instantiate other regression models...

    # Compute the evaluation metrics using the test data and predictions
    results = compute_metrics(y_test, preds_all, genes=genes)

    return reg, results

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error

class SimpleNN(nn.Module):
    def __init__(self, input_size, output_size):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)  # First hidden layer with 128 neurons
        self.fc2 = nn.Linear(128, 64)           # Second hidden layer with 64 neurons
        self.fc3 = nn.Linear(64, output_size)   # Output layer

    def forward(self, x):
        x = torch.relu(self.fc1(x))              # Activation function for first layer
        x = torch.relu(self.fc2(x))              # Activation function for second layer
        x = self.fc3(x)                           # Output layer (no activation for regression)
        return x

def train_test_reg_nn(X_train, X_test, y_train, y_test,
                   max_iter=1000, random_state=0, genes=None, learning_rate=0.001):
    """ Train a regression model using a neural network and evaluate its performance on test data """
    
    # Convert data to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    X_test_tensor = torch.FloatTensor(X_test)
    y_train_tensor = torch.FloatTensor(y_train)
    y_test_tensor = torch.FloatTensor(y_test)

    # Set random seed for reproducibility
    torch.manual_seed(random_state)

    # Initialize the neural network model
    input_size = X_train.shape[1]
    output_size = y_train.shape[1]
    model = SimpleNN(input_size=input_size, output_size=output_size)

    # Define loss function and optimizer
    criterion = nn.MSELoss()  # Mean Squared Error Loss for regression
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    for epoch in range(max_iter):
        model.train()  # Set the model to training mode
        
        optimizer.zero_grad()  # Zero the gradients
        outputs = model(X_train_tensor)  # Forward pass
        loss = criterion(outputs, y_train_tensor)  # Calculate loss
        
        loss.backward()  # Backward pass (compute gradients)
        optimizer.step()  # Update weights

        if (epoch + 1) % 100 == 0:  # Print loss every 100 epochs
            print(f'Epoch [{epoch + 1}/{max_iter}], Loss: {loss.item():.4f}')

    # Evaluation on test data
    model.eval()  # Set the model to evaluation mode
    with torch.no_grad():  # No need to compute gradients during evaluation
        preds_all = model(X_test_tensor).numpy()  # Make predictions

    # Compute the evaluation metrics using the test data and predictions
    results = compute_metrics(y_test, preds_all, genes=genes)

    return model, results

# Note: Ensure that compute_metrics is defined elsewhere in your code.

import torch
import torch.nn as nn
import torch.optim as optim

class CNNRegressor(nn.Module):
    def __init__(self, input_size, output_size):
        super(CNNRegressor, self).__init__()
        # Define the convolutional layers
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5)  # First convolutional layer
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5)  # Second convolutional layer
        self.pool = nn.MaxPool1d(kernel_size=2)  # Max pooling layer
        self.fc1 = nn.Linear(64 * ((input_size - 4) // 2 - 4), 128)  # Fully connected layer after convolutions
        self.fc2 = nn.Linear(128, output_size)  # Output layer

    def forward(self, x):
        x = x.unsqueeze(1)  # Add channel dimension for Conv1d (shape: [batch_size, channels, features])
        x = self.pool(torch.relu(self.conv1(x)))  # Apply first conv layer and pooling
        x = self.pool(torch.relu(self.conv2(x)))  # Apply second conv layer and pooling
        x = x.view(x.size(0), -1)  # Flatten the tensor for the fully connected layers
        x = torch.relu(self.fc1(x))  # First fully connected layer
        x = self.fc2(x)  # Output layer (no activation for regression)
        return x

def train_test_cnn(X_train, X_test, y_train, y_test,
                   max_iter=1000, random_state=0, genes=None, learning_rate=0.001):
    """ Train a regression model using a CNN and evaluate its performance on test data """
    
    # Convert data to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    X_test_tensor = torch.FloatTensor(X_test)
    y_train_tensor = torch.FloatTensor(y_train)
    y_test_tensor = torch.FloatTensor(y_test)

    # Set random seed for reproducibility
    torch.manual_seed(random_state)

    # Initialize the CNN model
    input_size = X_train.shape[1]  # Number of features (100)
    output_size = y_train.shape[1]  # Number of outputs (460)
    model = CNNRegressor(input_size=input_size, output_size=output_size)

    # Define loss function and optimizer
    criterion = nn.MSELoss()  # Mean Squared Error Loss for regression
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    for epoch in range(max_iter):
        model.train()  # Set the model to training mode
        
        optimizer.zero_grad()  # Zero the gradients
        outputs = model(X_train_tensor)  # Forward pass
        loss = criterion(outputs, y_train_tensor)  # Calculate loss
        
        loss.backward()  # Backward pass (compute gradients)
        optimizer.step()  # Update weights

        if (epoch + 1) % 100 == 0:  # Print loss every 100 epochs
            print(f'Epoch [{epoch + 1}/{max_iter}], Loss: {loss.item():.4f}')

    # Evaluation on test data
    model.eval()  # Set the model to evaluation mode
    with torch.no_grad():  # No need to compute gradients during evaluation
        preds_all = model(X_test_tensor).numpy()  # Make predictions

    # Compute the evaluation metrics using the test data and predictions
    results = compute_metrics(y_test, preds_all, genes=genes)

    return model, results

# Note: Ensure that compute_metrics is defined elsewhere in your code.

