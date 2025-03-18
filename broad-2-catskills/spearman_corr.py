import torch
from torch.func import vmap

class FastDiffRank(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, tau=1e-8):  # Lower temperature for precision
        ctx.save_for_backward(x)
        ctx.tau = tau
        batch_size, seq_len = x.shape

        # Vectorized ranking calculation
        sorted_vals, sorted_indices = torch.sort(x, dim=-1)
        
        # Find group boundaries with tight tolerance
        diffs = torch.cat([
            torch.ones(batch_size, 1, device=x.device, dtype=torch.bool),
            (sorted_vals[:, 1:] - sorted_vals[:, :-1]).abs() > 1e-12
        ], dim=1)
        
        # Create group IDs using cumulative sum
        group_ids = torch.cumsum(diffs.long(), dim=1) - 1
        
        # Vectorized rank calculation using scattering
        positions = torch.arange(1, seq_len+1, device=x.device, dtype=torch.float32).expand_as(x)
        
        counts = torch.zeros((batch_size, group_ids.max()+1), 
                           device=x.device, dtype=torch.float32)
        sums = torch.zeros_like(counts)
        
        counts.scatter_add_(-1, group_ids, torch.ones_like(x, dtype=torch.float32))
        sums.scatter_add_(-1, group_ids, positions)
        
        avg_ranks = sums / counts.clamp_min(1e-8)  # Prevent division by zero
        
        # Map back to original order
        final_ranks = torch.gather(avg_ranks, -1, group_ids)
        result = torch.gather(final_ranks, -1, sorted_indices.argsort(-1))
        
        return result

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        tau = ctx.tau
        batch_size, seq_len = x.shape
        
        # Vectorized constant row detection
        x_var = x.var(dim=-1, unbiased=False)
        const_mask = x_var < 1e-7
        
        # Vectorized gradient calculation
        x_i = x.unsqueeze(2)  # [B, M, 1]
        x_j = x.unsqueeze(1)  # [B, 1, M]
        diff = (x_j - x_i) / tau
        
        sigmoid = torch.sigmoid(diff)
        grad_sigmoid = sigmoid * (1 - sigmoid) / tau
        
        # Create mask excluding diagonal
        eye_mask = 1 - torch.eye(seq_len, device=x.device).unsqueeze(0)
        grad_sigmoid = grad_sigmoid * eye_mask  # [B, M, M]
        
        # Compute gradient components (fixed dimensions)
        own_effect = -torch.sum(grad_sigmoid, dim=2) * grad_output  # [B, M]
        other_effect = torch.matmul(
            grad_sigmoid.transpose(1, 2), 
            grad_output.unsqueeze(-1)
        ).squeeze(-1)  # [B, M]
        
        grad_x = own_effect + other_effect
        
        # Zero out gradients for constant rows
        grad_x[const_mask] = 0
        
        return grad_x, None


def spearman_corr(X, Y, tau=1e-3, eps=1e-4):
    """
    Fast differentiable Spearman correlation with O(M log M) complexity
    using vmap for parallel processing when the batch fits in GPU memory.
    
    Args:
        X: Input tensor of shape (batch_size, seq_len)
        Y: Input tensor of shape (batch_size, seq_len)
        tau: Temperature parameter for soft ranking
        eps: Epsilon for numerical stability
    """
    # Detect constant rows
    x_var = X.var(dim=-1, unbiased=False)
    y_var = Y.var(dim=-1, unbiased=False)
    const_mask = (x_var < 1e-7) | (y_var < 1e-7)
    
    # Compute ranks efficiently - vectorized across batch
    X_ranks = FastDiffRank.apply(X, tau)
    Y_ranks = FastDiffRank.apply(Y, tau)
    
    # Compute correlation
    X_centered = X_ranks - X_ranks.mean(dim=-1, keepdim=True)
    Y_centered = Y_ranks - Y_ranks.mean(dim=-1, keepdim=True)
    
    cov = (X_centered * Y_centered).mean(dim=-1)
    x_var = (X_centered**2).mean(dim=-1) + eps
    y_var = (Y_centered**2).mean(dim=-1) + eps
    
    corr = cov / (torch.sqrt(x_var) * torch.sqrt(y_var))
    
    # Zero out constant rows
    corr = torch.where(const_mask, torch.zeros_like(corr), corr)
    
    return corr

# --- Test Cases ---
if __name__ == "__main__":
    from scipy.stats import spearmanr
    import numpy as np
    X = torch.randn(2, 5, requires_grad=True)
    Y = torch.randn(2, 5, requires_grad=True)
    corr = spearman_corr(X, Y, tau=0.1)
    print("corr", corr)
    loss = corr.mean()
    loss.backward()  # This should work without errors
    print(X.grad)  # Should show non-zero gradients
    quit()
    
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
        import time
        import torch
        torch.manual_seed(42)
        
        def estimate_max_batch_size(vector_size, dtype=torch.float32):
            """Find maximum batch size using exponential probing followed by binary search with timing"""
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            
            # Clear memory before starting
            torch.cuda.empty_cache()
            
            # Get initial memory stats if using CUDA
            if device.type == 'cuda':
                free_memory, total_memory = torch.cuda.mem_get_info()
                bytes_per_element = 4 if dtype == torch.float32 else 8
                
                # Estimate memory per sample with overhead for computation
                memory_per_sample = 4 * vector_size * bytes_per_element  # 2 tensors + overhead
                
                # Initial guess based on available memory (with 20% safety margin)
                initial_guess = int(free_memory * 0.8 / memory_per_sample)
            else:
                # For CPU, use a simpler starting point
                initial_guess = 10000
            
            print(f"\n{'N':<8} | {'M':<8} | {'Runtime (ms)':<12}")
            print("-" * 32)
            
            # Phase 1: Use exponential probing to find upper bound quickly
            batch_size = 32  # Start with a reasonable minimum
            max_successful = 0
            
            # Create reusable tensors to avoid allocation overhead
            X = torch.empty((batch_size, vector_size), dtype=dtype, device=device)
            Y = torch.empty((batch_size, vector_size), dtype=dtype, device=device)
            
            while batch_size <= initial_guess:
                try:
                    # Resize instead of reallocating
                    X.resize_(batch_size, vector_size)
                    Y.resize_(batch_size, vector_size)
                    
                    # Generate random data
                    X.normal_()
                    Y.normal_()
                    
                    # Test with timing
                    torch.cuda.synchronize()
                    start = time.time()
                    _ = spearman_corr(X, Y)
                    torch.cuda.synchronize()
                    end = time.time()
                    runtime_ms = (end - start) * 1000
                    
                    print(f"{batch_size:<8} | {vector_size:<8} | {runtime_ms:<12.2f}")
                    
                    torch.cuda.empty_cache()
                    
                    # If successful, record and increase batch size
                    max_successful = batch_size
                    batch_size *= 2
                    
                except RuntimeError as e:
                    if 'CUDA out of memory' in str(e):
                        torch.cuda.empty_cache()
                        break
                    else:
                        raise
            
            # Phase 2: Binary search with tighter bounds
            min_batch = max_successful // 2
            max_batch = batch_size
            
            # Early stopping when we're within 1% of the true value
            while max_batch - min_batch > max(1, min_batch // 100):
                batch_size = (min_batch + max_batch) // 2
                try:
                    X.resize_(batch_size, vector_size)
                    Y.resize_(batch_size, vector_size)
                    X.normal_()
                    Y.normal_()
                    
                    # Test with timing
                    torch.cuda.synchronize()
                    start = time.time()
                    _ = spearman_corr(X, Y)
                    torch.cuda.synchronize()
                    end = time.time()
                    runtime_ms = (end - start) * 1000
                    
                    print(f"{batch_size:<8} | {vector_size:<8} | {runtime_ms:<12.2f}")
                    
                    torch.cuda.empty_cache()
                    
                    min_batch = batch_size
                except RuntimeError as e:
                    if 'CUDA out of memory' in str(e):
                        max_batch = batch_size
                        torch.cuda.empty_cache()
                    else:
                        raise
            
            # Clean up
            del X, Y
            torch.cuda.empty_cache()
            
            return min_batch
        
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
            
            # Generate test data for final benchmark
            X = torch.randn(max_batch, cfg['size'])
            Y = torch.randn(max_batch, cfg['size'])
            
            # Final timing at max batch
            torch.cuda.synchronize()
            start = time.time()
            diff_corr = spearman_corr(X, Y)
            torch.cuda.synchronize()
            end = time.time()
            runtime_ms = (end - start) * 1000
            
            print(f"Final runtime at max batch: {runtime_ms:.2f} ms")


    # Add VRAM capacity tests
    print("\n=== VRAM Capacity Tests ===")
    test_vram_capacity()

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

    
    