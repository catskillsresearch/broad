import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from MLPRegressor import MLPRegressor
from compute_metrics import compute_metrics

def train_test_reg(X_train, X_test, y_train, y_test,
                   max_iter=3000, random_state=0, genes=None, alpha=None, method='ridge'):
    """ Train a regression model and evaluate its performance on test data """

    if method == 'ridge':
        # Original Ridge regression code...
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

    elif method == 'mlp':
        # Set random seed for reproducibility
        torch.manual_seed(random_state)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Standardize the input features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Convert data to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train_scaled)
        y_train_tensor = torch.FloatTensor(y_train)
        X_test_tensor = torch.FloatTensor(X_test_scaled)

        # Initialize and train the MLP model
        input_dim = X_train.shape[1]
        output_dim = y_train.shape[1]
        reg = MLPRegressor(input_dim, output_dim)

        reg = reg.to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(reg.parameters(), lr=0.00025, weight_decay=1e-5)
        X_train_tensor = X_train_tensor.to(device).float()
        y_train_tensor = y_train_tensor.to(device).float()
        print("DEVICE", device, "GOGOGO")
        # Training loop
        batch_size = 2000000
        for epoch in range(max_iter):
            for i in range(0, len(X_train_tensor), batch_size):
                batch_X = X_train_tensor[i:i+batch_size]
                batch_y = y_train_tensor[i:i+batch_size]
                
                optimizer.zero_grad()
                outputs = reg(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
            
            if (epoch + 1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{max_iter}], Loss: {loss.item():.4f}')

        # Make predictions on the test data
        reg.eval()
        X_test_tensor = X_test_tensor.to(device).float()
        with torch.no_grad():
            preds_all = reg(X_test_tensor)
        preds_all = preds_all.to("cpu").float().numpy()
    else:
        raise ValueError("Unsupported method. Choose 'ridge' or 'mlp'.")

    # Compute the evaluation metrics using the test data and predictions
    results = compute_metrics(y_test, preds_all, genes=genes)

    return reg, results
