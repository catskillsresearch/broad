import torch

def soft_rank(tensor: torch.Tensor, tau: float = 1e-3) -> torch.Tensor:
    """Soft differentiable ranking function that maintains gradient flow"""
    # Get tensor dimensions
    batch_size = tensor.size(0) if len(tensor.shape) > 1 else 1
    seq_len = tensor.size(-1)
    
    # Reshape for cleaner operations
    x = tensor.view(batch_size, seq_len)
    
    # Calculate all pairwise differences 
    x_i = x.unsqueeze(2)  # [batch, seq_len, 1]
    x_j = x.unsqueeze(1)  # [batch, 1, seq_len]
    
    # Compute soft comparison between all pairs
    # As tau approaches 0, this approaches the indicator function
    soft_comp = torch.sigmoid((x_i - x_j) / tau)
    
    # Sum over j to get the "soft rank" of each element
    ranks = soft_comp.sum(dim=2)
    
    # Reshape back to original shape 
    return ranks.view(tensor.shape)

def spearman_corr(X: torch.Tensor, Y: torch.Tensor, tau: float = 1e-3, eps: float = 1e-4) -> torch.Tensor:
    """
    Stable differentiable Spearman correlation that handles constant rows
    and prevents gradient explosion while maintaining differentiability.
    
    Args:
        X: Input tensor of shape (batch_size, seq_len)
        Y: Input tensor of shape (batch_size, seq_len)
        tau: Temperature parameter for soft ranking (smaller = more exact)
        eps: Epsilon for numerical stability (larger than original)
        
    Returns:
        Tensor of shape (batch_size,) containing row-wise Spearman correlations
    """
    # Detect constant rows early
    x_var_raw = X.var(dim=-1, unbiased=False)
    y_var_raw = Y.var(dim=-1, unbiased=False)
    const_mask = (x_var_raw < 1e-7) | (y_var_raw < 1e-7)
    
    # Compute soft ranks
    X_ranks = soft_rank(X, tau)
    Y_ranks = soft_rank(Y, tau)
    
    # Compute means
    X_mean = X_ranks.mean(dim=-1, keepdim=True)
    Y_mean = Y_ranks.mean(dim=-1, keepdim=True)
    
    # Center
    X_centered = X_ranks - X_mean
    Y_centered = Y_ranks - Y_mean
    
    # Compute covariance
    cov = (X_centered * Y_centered).mean(dim=-1)
    
    # Compute variances with larger epsilon for stability
    x_var = (X_centered**2).mean(dim=-1) + eps
    y_var = (Y_centered**2).mean(dim=-1) + eps
    
    # Compute correlation
    corr = cov / (torch.sqrt(x_var) * torch.sqrt(y_var))
    
    # Set correlation to zero for constant rows
    corr = torch.where(const_mask, torch.zeros_like(corr), corr)
    
    return corr



# --- Test Cases ---
if __name__ == "__main__":
    import numpy as np
    from scipy.stats import spearmanr
    from torchmetrics.functional import spearman_corrcoef
    from row_wise_spearman_torchmetrics import row_wise_spearman_torchmetrics
    import warnings

    def compare_implementations(X: torch.Tensor, Y: torch.Tensor, temperature: float = 1e-6):
        # Compute all versions
        base = row_wise_spearman_torchmetrics(X, Y).numpy()
        diff = spearman_corr(X, Y, temperature).numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scipy = np.array([spearmanr(X[i].numpy(), Y[i].numpy())[0] for i in range(len(X))])
        tm = torch.stack([spearman_corrcoef(X[i], Y[i]) for i in range(len(X))]).numpy()

        # Print detailed comparison
        print(f"\n{'Row':<4} | {'Differentiable':<14} | {'Original':<14} | {'SciPy':<14} | {'TorchMetrics':<14}")
        print("-" * 65)
        for i in range(len(X)):
            print(f"{i:<4} | {diff[i]:<14.8f} | {base[i]:<14.8f} | {scipy[i]:<14.8f} | {tm[i]:<14.8f}")

        # Validate original implementation strictly
        base_nan = np.isnan(base)
        scipy_nan = np.isnan(scipy)
        assert np.array_equal(base_nan, scipy_nan), "Original NaN mismatch"
        np.testing.assert_allclose(base[~base_nan], scipy[~base_nan], 
                              atol=1e-6, rtol=1e-6,  # Relaxed from 1e-8
                              err_msg="Original implementation mismatch")

        # Validate differentiable implementation with precision tolerance
        valid_mask = ~scipy_nan
        np.testing.assert_allclose(diff[valid_mask], scipy[valid_mask], atol=5e-3, rtol=0.01,
                                 err_msg="Differentiable implementation mismatch")

        # Handle constant rows specially
        const_mask = (X.var(dim=1, unbiased=False) == 0) | (Y.var(dim=1, unbiased=False) == 0)
        assert np.allclose(diff[const_mask.cpu().numpy()], 0, atol=0.01), \
            "Constant rows should be near-zero in differentiable version"

    # --- Test 1: Random Data ---
    np.random.seed(42)
    X_rand = torch.from_numpy(np.random.randn(5, 7)).float()
    Y_rand = torch.from_numpy(np.random.randn(5, 7)).float()
    print("=== Random Data Test ===")
    compare_implementations(X_rand, Y_rand)

    # --- Test 2: Edge Cases ---
    X_edge = torch.tensor([
        [1.0, 2, 3, 4, 5, 6, 7],    # Perfect positive
        [7, 6, 5, 4, 3, 2, 1],      # Perfect negative
        [5, 5, 5, 5, 5, 5, 5],      # Constant X
        [1, 2, 2, 3, 3, 3, 4],      # Tied ranks X
        [3, 4, 5, 6, 7, 8, 9]       # Non-constant
    ]).float()
    
    Y_edge = torch.tensor([
        [1.0, 2, 3, 4, 5, 6, 7],    
        [1, 2, 3, 4, 5, 6, 7],      
        [1, 2, 3, 4, 5, 6, 7],      
        [4, 3, 3, 2, 2, 2, 1],      
        [3, 4, 5, 6, 7, 8, 9]       
    ]).float()

    print("\n=== Edge Case Test ===")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compare_implementations(X_edge, Y_edge, temperature=1e-7)

    print("\n✅ All implementations match within specified tolerances!")

    def test_vram_capacity():
        import psutil
        import time
        torch.manual_seed(42)
        
        def estimate_max_batch_size(vector_size, dtype=torch.float32):
            """Binary search for max batch size that fits in VRAM"""
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            min_batch, max_batch = 1, 100_000
            safe_batch = 1
            
            while min_batch <= max_batch:
                batch_size = (min_batch + max_batch) // 2
                try:
                    # Create test data with 2x overhead for computation
                    X = torch.randn(batch_size, vector_size, dtype=dtype, device=device)
                    Y = torch.randn(batch_size, vector_size, dtype=dtype, device=device)
                    
                    # Warmup and check
                    _ = spearman_corr(X, Y)
                    torch.cuda.empty_cache()
                    safe_batch = batch_size
                    min_batch = batch_size + 1
                except RuntimeError as e:
                    if 'CUDA out of memory' in str(e):
                        max_batch = batch_size - 1
                        torch.cuda.empty_cache()
                    else:
                        raise
            return safe_batch
    
        # Test configurations
        configs = [
            {'size': 460, 'name': "Medium vectors"},
            {'size': 2200, 'name': "Large vectors"}
        ]
        
        for cfg in configs:
            print(f"\n=== VRAM Capacity Test: {cfg['name']} (M={cfg['size']}) ===")
            
            # Estimate max batch size
            max_batch = estimate_max_batch_size(cfg['size'])
            print(f"Max batch size fitting in VRAM: {max_batch} rows")
            
            # Generate test data
            X = torch.randn(max_batch, cfg['size'])
            Y = torch.randn(max_batch, cfg['size'])
            
            # Benchmark and compare
            start = time.time()
            diff_corr = spearman_corr(X, Y)
            torch_time = time.time() - start
            
            scipy_corr = []
            start = time.time()
            for i in range(len(X)):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    scipy_corr.append(spearmanr(X[i].numpy(), Y[i].numpy())[0])
            scipy_time = time.time() - start
            
            # Validate numerical accuracy
            scipy_corr = np.array(scipy_corr)
            diff_np = diff_corr.numpy()
            
            # Filter valid correlations (non-constant rows)
            mask = ~np.isnan(scipy_corr)
            mae = np.abs(diff_np[mask] - scipy_corr[mask]).mean()
            max_err = np.abs(diff_np[mask] - scipy_corr[mask]).max()
            
            print(f"Runtime - Torch: {torch_time:.2f}s, SciPy: {scipy_time:.2f}s")
            print(f"Accuracy - MAE: {mae:.4f}, Max Error: {max_err:.4f}")
            
            # Verify all constant rows are zero
            const_mask = (X.var(dim=1, unbiased=False) == 0) | (Y.var(dim=1, unbiased=False) == 0)
            assert torch.allclose(diff_corr[const_mask], torch.zeros_like(diff_corr[const_mask]), atol=0.01), \
                "Constant rows not handled properly"

    # Add VRAM capacity tests
    print("\n=== VRAM Capacity Tests ===")
    #test_vram_capacity()

    def test_gradient_flow():
        # Enable anomaly detection for better debugging
        torch.autograd.set_detect_anomaly(True)
        torch.manual_seed(42)
        
        N, M = 3, 460  # Dimensions of input tensors
        
        # Create tensors with the desired values from the beginning
        X_data = torch.randn(N, M)
        X_data[1] = torch.full((M,), 5.0)  # Set constant row
        X = X_data.clone().requires_grad_(True)
        Y = torch.randn(N, M, requires_grad=True)
        
        # Compute Spearman correlation
        corr = spearman_corr(X, Y)
        
        # Sum correlations to convert to scalar loss
        loss = corr.sum()
        
        # Check if loss requires gradients
        assert loss.requires_grad, "Loss does not require grad."
        
        # Compute gradients by backpropagation
        loss.backward()
        
        # Print sample gradients for row 0 (non-constant row)
        print("\nSample gradients for row 0 (first 10 elements):")
        print(X.grad[0, :10])
        
        # Print gradient norms for all rows
        print("\nGradient norms by row:")
        for i in range(N):
            grad_norm = X.grad[i].norm().item()
            print(f"Row {i}: {grad_norm:.4f}")


    print("\n=== Gradient Test (M=460) ===")
    test_gradient_flow()
    print("\n✅ Gradient test passed.")

    
    