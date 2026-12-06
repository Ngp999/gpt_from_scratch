import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        # Query, Key and Value projections
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

        # Final output projection
        self.output_projection = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        batch_size, seq_length, _ = x.shape

        # Project input into Q, K and V
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Split embedding dimension into attention heads:
        # (B, T, E) -> (B, H, T, head_dim)
        Q = Q.view(
            batch_size, seq_length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        K = K.view(
            batch_size, seq_length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        V = V.view(
            batch_size, seq_length, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # PyTorch SDPA applies scaled dot-product attention.
        # is_causal=True prevents each position from seeing future tokens.
        # On supported CUDA hardware/dtypes, PyTorch can select an efficient
        # attention kernel without materializing the full attention matrix.
        head_output = F.scaled_dot_product_attention(
            Q,
            K,
            V,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=True,
        )

        # Concatenate heads: (B, H, T, head_dim) -> (B, T, E)
        head_output = head_output.transpose(1, 2).contiguous().view(
            batch_size,
            seq_length,
            self.embedding_dim,
        )

        return self.output_projection(head_output)
