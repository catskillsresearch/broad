import os, joblib, torch
from MLPRegressor import MLPRegressor

def load_models_from_directories(base_path):
    """
    Load all trained regression models (one model for each cross-validation split)
    Load 'model_ridge.pkl' or 'model_mlp.pkl' from each directory within the base_path.

    :param base_path: The parent directory containing split subdirectories.
    :return: A dictionary where keys are directory names and values are the loaded models.
    """
    models = {}
    print("BASE_PATH", base_path)
    for name in os.listdir(base_path):
        dir_path = os.path.join(base_path, name)
        if os.path.isdir(dir_path):
            ridge_path = os.path.join(dir_path, 'model_ridge.pkl')
            mlp_path = os.path.join(dir_path, 'model_mlp.pkl')
            print("MLP_PATH", mlp_path)
            if os.path.exists(ridge_path):
                models[name] = joblib.load(ridge_path)
                print(f"Loaded Ridge model from {ridge_path}")
            elif os.path.exists(mlp_path):
                # Load the MLP model
                input_dim = 1024  # Assuming max input dimension
                output_dim = 460  # Number of gene expressions
                print(f"LOADING MLP model from {mlp_path}")
                model = MLPRegressor(input_dim, output_dim)
                model.load_state_dict(torch.load(mlp_path))
                models[name] = model
                print(f"Loaded MLP model from {mlp_path}")
            else:
                print(f"No model found in {dir_path}")

    return models
