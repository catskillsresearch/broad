import os, joblib, torch

def save_model(reg, save_dir, method):

    os.makedirs(save_dir, exist_ok = True)

    """Save the model based on its type"""
    model_path = os.path.join(save_dir, f'model_{method}.pkl')
    
    if method == 'ridge':
        joblib.dump(reg, model_path)
    elif method == 'mlp':
        torch.save(reg, model_path)
    else:
        raise ValueError(f"Unsupported method: {method}")
    
    print(f"{method.capitalize()} model saved in '{model_path}'")
    return model_path
