
import torch
import torch.nn as nn

from model.attention import MultiHeadAttention
from model.feed_forward import FeedForward


class TransformerBlock(nn.Module):

    def __init__(self, embedding_dim, num_heads):
        super().__init__()

        self.layer_norm1 = nn.LayerNorm(embedding_dim)
        self.layer_norm2 = nn.LayerNorm(embedding_dim)

        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads
        )

        self.ffn = FeedForward(embedding_dim)

    def forward(self, x):

        # Attention + Residual
        normalized = self.layer_norm1(x)
        attention_output = self.attention(normalized)
        x = x + attention_output

        # FeedForward + Residual
        normalized = self.layer_norm2(x)
        ffn_output = self.ffn(normalized)
        x = x + ffn_output

        return x
