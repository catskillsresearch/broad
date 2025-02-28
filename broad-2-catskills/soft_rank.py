import triton
import triton.language as tl
import torch

@triton.jit
def soft_rank_forward_kernel(
    tensor_ptr, ranks_ptr,
    stride_batch, stride_feat,
    reg_strength,
    B, N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    
    # Load entire row for this batch element
    row_offsets = pid * stride_batch + tl.arange(0, BLOCK_SIZE) * stride_feat
    mask = tl.arange(0, BLOCK_SIZE) < N
    row = tl.load(tensor_ptr + row_offsets, mask=mask, other=0.0)
    
    # Compute pairwise differences
    diffs = row[:, None] - row[None, :]
    diffs = diffs / reg_strength
    
    # Compute sigmoid and sum
    sigmoids = 1.0 / (1.0 + tl.exp(-diffs))
    rank = tl.sum(sigmoids, axis=1) - 0.5 
    
    # Store results
    tl.store(ranks_ptr + row_offsets, rank, mask=mask)

@triton.jit
def soft_rank_backward_kernel(
    grad_output_ptr, tensor_ptr, grad_input_ptr,
    stride_batch, stride_feat,
    reg_strength,
    B, N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    
    # Load data for this batch element
    row_offsets = pid * stride_batch + tl.arange(0, BLOCK_SIZE) * stride_feat
    mask = tl.arange(0, BLOCK_SIZE) < N
    x = tl.load(tensor_ptr + row_offsets, mask=mask, other=0.0)
    grad_out = tl.load(grad_output_ptr + row_offsets, mask=mask, other=0.0)
    
    # Compute pairwise differences
    diffs = x[:, None] - x[None, :]
    diffs = diffs / reg_strength
    
    # Compute sigmoid derivatives
    sigmoids = 1.0 / (1.0 + tl.exp(-diffs))
    dsigmoid = sigmoids * (1.0 - sigmoids) / reg_strength
    
    # Compute gradient contributions
    grad_self = tl.sum(grad_out[None, :] * dsigmoid, axis=1)
    grad_others = tl.sum(grad_out[:, None] * dsigmoid, axis=0)
    total_grad = grad_self - grad_others
    
    # Store gradients
    tl.store(grad_input_ptr + row_offsets, total_grad, mask=mask)

class SoftRankAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, reg_strength):
        B, N = x.shape
        ranks = torch.empty_like(x)
        
        # Optimize block size based on tensor dimensions
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (B,)
        
        soft_rank_forward_kernel[grid](
            x, ranks,
            x.stride(0), x.stride(1),
            reg_strength,
            B=B, N=N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        
        ctx.save_for_backward(x, ranks)
        ctx.reg_strength = reg_strength
        return ranks

    @staticmethod
    def backward(ctx, grad_output):
        x, ranks = ctx.saved_tensors
        B, N = x.shape
        grad_input = torch.zeros_like(x)
        
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (B,)
        
        soft_rank_backward_kernel[grid](
            grad_output, x, grad_input,
            x.stride(0), x.stride(1),
            ctx.reg_strength,
            B=B, N=N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        
        return grad_input, None

def soft_rank(x, regularization_strength=0.45):
    print("START soft_rank", x.shape, regularization_strength)
    result = SoftRankAutograd.apply(x, regularization_strength)
    print("FINISH soft_rank")
    return result


# Verification test
if __name__ == "__main__":
    from hard_rank import hard_rank
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Create leaf tensor directly on target device
    x = torch.tensor(
        [[3.0, 1.0, 2.0], 
         [5.0, 2.0, 7.0]],
        requires_grad=True,
        device=device  # Critical change: create on device directly
    )
    for reg in [0.05, 0.1, 0.3, 0.5, 1.0]:
        print("reg", reg)
        print("SOFT:", soft_rank(x, reg))
        print("HARD:", hard_rank(x))

    # Forward pass
    loss = soft_rank(x, 0.5).sum()
    
    # Backward pass
    loss.backward()
    
    print("Gradients:", x.grad)  # Should now show valid gradients
