import torch
from torch import nn
import torch.nn.functional as F

class PyTorchMemoryEfficientAttention(nn.Module):
    def __init__(self, dim, heads=2, dim_head=32):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        # Reduced parameter projections
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim//2),
            nn.GELU(),
            nn.Linear(dim//2, dim)
        )

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.contiguous().view(t.size(0), -1, self.heads, t.size(-1) // self.heads), qkv)
        
        q = q.transpose(1, 2) * self.scale
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Use optimized attention implementation
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False
        )

        attn_output = attn_output.transpose(1, 2).reshape(x.shape)
        return self.to_out(attn_output)