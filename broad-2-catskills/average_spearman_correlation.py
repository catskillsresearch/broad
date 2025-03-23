import torch

class FastDiffRank(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, tau):  # Lower temperature for precision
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
        gene_std = x.std(dim=1, keepdim=True)
        diff = (x_j - x_i) / (tau * gene_std.unsqueeze(2) + 1e-6)
        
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


def spearman_corr(X, Y, tau, eps=1e-4):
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

def average_spearman_correlation(y_hat, y, tau):
    rho = spearman_corr(y_hat, y, tau)
    rhom = rho.mean()
    return rhom
