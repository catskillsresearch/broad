import torch
from torchmetrics.functional import spearman_corrcoef

def row_wise_spearman_torchmetrics(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """
    Compute row-wise Spearman correlation between two matrices using TorchMetrics.
    
    Args:
        X: Tensor of shape (batch_size, seq_len)
        Y: Tensor of shape (batch_size, seq_len)
        
    Returns:
        Tensor of shape (batch_size,) containing Spearman correlations for each row
    """
    assert X.shape == Y.shape, "X and Y must have the same shape"
    batch_size = X.shape[0]
    correlations = torch.zeros(batch_size, dtype=torch.float32, device=X.device)
    
    # Detect constant rows
    x_var = X.var(dim=1, unbiased=False)
    y_var = Y.var(dim=1, unbiased=False)
    constant_mask = (x_var == 0) | (y_var == 0)
    
    for i in range(batch_size):
        if constant_mask[i]:
            correlations[i] = torch.nan
        else:
            correlations[i] = spearman_corrcoef(X[i], Y[i])
    
    return correlations

if __name__ == "__main__":
    import numpy as np
    from scipy.stats import spearmanr

    def scipy_ground_truth(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Reference implementation using SciPy"""
        return np.array([spearmanr(x, y)[0] for x, y in zip(X, Y)])

    # Test against SciPy with fixed seed
    np.random.seed(42)
    X_np = np.random.randn(5, 7)
    Y_np = np.random.randn(5, 7)
    
    # SciPy results
    scipy_corrs = scipy_ground_truth(X_np, Y_np)
    
    # PyTorch results
    X_torch = torch.from_numpy(X_np).float()
    Y_torch = torch.from_numpy(Y_np).float()
    torch_corrs = row_wise_spearman_torchmetrics(X_torch, Y_torch).numpy()

    # Numerical comparison with NaN handling
    nan_mask = np.isnan(scipy_corrs)
    assert np.array_equal(nan_mask, np.isnan(torch_corrs)), "NaN positions mismatch"
    
    # Tolerance for floating point differences
    np.testing.assert_allclose(
        torch_corrs[~nan_mask],
        scipy_corrs[~nan_mask],
        atol=1e-6,
        err_msg="Correlation values mismatch"
    )
    
    print(f"PyTorch correlations:\n{torch_corrs}")
    print(f"SciPy correlations:\n{scipy_corrs}")
    print("✅ All correlations match within tolerance!")

    import numpy as np
    from scipy.stats import spearmanr
    from torchmetrics.functional import spearman_corrcoef
    import warnings

    # Test case where X has a constant row and Y has variance
    X = torch.tensor([
        [1.0, 2, 3, 4, 5, 6, 7],    # Perfect positive
        [7, 6, 5, 4, 3, 2, 1],      # Perfect negative
        [5, 5, 5, 5, 5, 5, 5],      # Constant X (should be NaN)
        [1, 2, 2, 3, 3, 3, 4],      # Tied ranks X
        [3, 4, 5, 6, 7, 8, 9]       # Non-constant
    ])
    
    Y = torch.tensor([
        [1.0, 2, 3, 4, 5, 6, 7],    # Same as X
        [1, 2, 3, 4, 5, 6, 7],      # Reverse relationship
        [1, 2, 3, 4, 5, 6, 7],      # Y has variance but X is constant
        [4, 3, 3, 2, 2, 2, 1],      # Tied ranks Y
        [3, 4, 5, 6, 7, 8, 9]       # Same pattern
    ])

    # Suppress SciPy constant warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scipy_results = np.array([
            spearmanr(X[i].numpy(), Y[i].numpy())[0]
            for i in range(X.shape[0])
        ])
    
    # Custom implementation
    custom = row_wise_spearman_torchmetrics(X, Y).numpy()
    
    # TorchMetrics validation
    tm_results = torch.stack([
        spearman_corrcoef(X[i], Y[i]) 
        for i in range(X.shape[0])
    ]).numpy()

    tm_var_mask = (X.var(dim=1, unbiased=False) == 0) | (Y.var(dim=1, unbiased=False) == 0)
    tm_results[tm_var_mask] = torch.nan

    # Validate NaN positions match across all implementations
    nan_mask = np.isnan(scipy_results)
    assert np.array_equal(nan_mask, np.isnan(custom)), \
        f"NaN mismatch\nCustom: {np.isnan(custom)}\nSciPy: {nan_mask}"
    assert np.array_equal(nan_mask, np.isnan(tm_results)), \
        f"NaN mismatch\nTorchMetrics: {np.isnan(tm_results)}\nSciPy: {nan_mask}"

    # Validate numerical values where valid
    valid_mask = ~nan_mask
    np.testing.assert_allclose(custom[valid_mask], scipy_results[valid_mask], 
                             atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(custom[valid_mask], tm_results[valid_mask],
                             atol=1e-5, rtol=1e-4)

    print("✅ All implementations match!")
    print(f"Custom:\n{custom}")
    print(f"SciPy:\n{scipy_results}")
    print(f"TorchMetrics:\n{tm_results}")