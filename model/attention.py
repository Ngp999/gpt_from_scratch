import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads):
        super().__init__()

        assert embedding_dim % num_heads == 0

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        # Query, Key and Value projections
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

        # Final output projection
        self.output_projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

    def forward(self, x):

        batch_size, seq_length, embedding_dim = x.shape

        # Step 1: Linear projections
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Step 2: Split into multiple heads
        Q = Q.view(batch_size, seq_length, self.num_heads, self.head_dim)
        K = K.view(batch_size, seq_length, self.num_heads, self.head_dim)
        V = V.view(batch_size, seq_length, self.num_heads, self.head_dim)

        # Step 3: Transpose
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # Step 4: Calculate attention scores
        scores = Q @ K.transpose(-2, -1)

        # Step 5: Scale attention scores
        scores = scores / math.sqrt(self.head_dim)

        # Step 6: Causal masking
        mask = torch.tril(
            torch.ones(seq_length, seq_length, device=x.device)
        ).bool()

        scores = scores.masked_fill(
            ~mask,
            float('-inf')
        )

        # Step 7: Softmax
        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        # Step 8: Weighted sum
        head_output = attention_weights @ V

        # Step 9: Concatenate attention heads
        head_output = head_output.transpose(1, 2)

        head_output = head_output.contiguous().view(
            batch_size,
            seq_length,
            self.embedding_dim
        )

        # Step 10: Final output projection
        output = self.output_projection(head_output)

        return output
