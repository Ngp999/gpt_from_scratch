
import torch
import torch.nn as nn

from model.transformer_block import TransformerBlock


class GPTBackbone(nn.Module):

    def __init__(self, embedding_dim, num_heads, num_layers):
        super().__init__()

        self.transformer_blocks = nn.Sequential(
            *[
                TransformerBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads
                )
                for _ in range(num_layers)
            ]
        )

        self.final_layer_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x):

        x = self.transformer_blocks(x)

        x = self.final_layer_norm(x)

        return x


class GPTLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        num_heads,
        num_layers,
        max_seq_length
    ):
        super().__init__()

        # Token embeddings
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        # Positional embeddings
        self.position_embedding = nn.Embedding(
            max_seq_length,
            embedding_dim
        )

        # Transformer backbone
        self.backbone = GPTBackbone(
            embedding_dim,
            num_heads,
            num_layers
        )

        # Language modeling head
        self.lm_head = nn.Linear(
            embedding_dim,
            vocab_size
        )

        self.max_seq_length = max_seq_length

    def forward(self, input_ids):

        batch_size, seq_length = input_ids.shape

        if seq_length > self.max_seq_length:
            raise ValueError("Sequence exceeds maximum context length")

        positions = torch.arange(
            seq_length,
            device=input_ids.device
        )

        token_embeddings = self.token_embedding(input_ids)
        position_embeddings = self.position_embedding(positions)

        x = token_embeddings + position_embeddings

        x = self.backbone(x)

        logits = self.lm_head(x)

        return logits
