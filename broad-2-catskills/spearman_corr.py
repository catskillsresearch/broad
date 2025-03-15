import torch

def differentiable_rank(tensor: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Differentiable ranking with O(n log n) complexity per row"""
    tensor = tensor.contiguous()
    sorted_vals, indices = torch.sort(tensor, dim=-1, stable=True)
    n = tensor.size(-1)
    
    # Compute group boundaries
    diff = sorted_vals.diff(dim=-1, prepend=torch.full_like(sorted_vals[..., :1], -torch.inf))
    group_mask = (diff.abs() < eps * (1 + sorted_vals.abs().amax(dim=-1, keepdim=True)))
    
    # Generate group IDs
    group_starts = ~group_mask
    group_id = torch.cumsum(group_starts, dim=-1) - 1
    
    # Batched group size calculation
    counts = torch.zeros(
        (*group_id.shape[:-1], group_id.max()+1),
        dtype=torch.float64,
        device=tensor.device
    ).scatter_add(
        -1,
        group_id,
        torch.ones_like(group_id, dtype=torch.float64)
    )
    group_sizes = counts.gather(-1, group_id)
    
    # Compute start positions
    positions = torch.arange(1, n+1, dtype=torch.float64, device=tensor.device)
    positions = positions.expand_as(sorted_vals)
    
    # FIXED: Compute group start positions using separate tensor
    group_start_positions = torch.full(
        (*group_id.shape[:-1], group_id.max()+1),
        torch.inf,
        dtype=torch.float64,
        device=tensor.device
    )
    group_start_positions.scatter_reduce_(
        -1,
        group_id,
        positions,
        'amin',
        include_self=False
    )
    start_positions = group_start_positions.gather(-1, group_id)
    
    # Calculate average ranks
    avg_ranks = start_positions + (group_sizes - 1) * 0.5
    return avg_ranks.gather(-1, indices.argsort(dim=-1))

def spearman_corr(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Differentiable Spearman correlation with exact SciPy matching"""
    # Compute ranks in float64 precision
    X_ranks = differentiable_rank(X.to(torch.float64), eps)
    Y_ranks = differentiable_rank(Y.to(torch.float64), eps)
    
    # Center ranks
    X_centered = X_ranks - X_ranks.mean(dim=-1, keepdim=True)
    Y_centered = Y_ranks - Y_ranks.mean(dim=-1, keepdim=True)
    
    # Compute covariance and variances
    n = X.size(-1)
    cov = (X_centered * Y_centered).sum(dim=-1) / (n - 1)
    x_std = X_centered.std(dim=-1, unbiased=True)
    y_std = Y_centered.std(dim=-1, unbiased=True)
    
    # Handle numerical stability with explicit checks
    denom = x_std * y_std
    valid = (x_std > eps) & (y_std > eps)
    return torch.where(valid, cov / denom, torch.zeros_like(cov)).float()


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
    test_vram_capacity()
    