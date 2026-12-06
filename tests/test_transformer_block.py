
import torch

from model.transformer_block import TransformerBlock


def test_transformer_block_output_shape():

    batch_size = 2
    seq_length = 4
    embedding_dim = 8
    num_heads = 2

    x = torch.randn(
        batch_size,
        seq_length,
        embedding_dim
    )

    block = TransformerBlock(
        embedding_dim=embedding_dim,
        num_heads=num_heads
    )

    output = block(x)

    assert output.shape == (
        batch_size,
        seq_length,
        embedding_dim
    )


def test_transformer_block_gradient_flow():

    x = torch.randn(2, 4, 8, requires_grad=True)

    block = TransformerBlock(
        embedding_dim=8,
        num_heads=2
    )

    output = block(x)

    loss = output.mean()
    loss.backward()

    assert x.grad is not None

    # Attention parameters receive gradients
    assert block.attention.query.weight.grad is not None

    # FeedForward parameters receive gradients
    assert block.ffn.network[0].weight.grad is not None


def test_transformer_block_different_input_shapes():

    block = TransformerBlock(
        embedding_dim=16,
        num_heads=4
    )

    test_shapes = [
        (1, 5, 16),
        (2, 8, 16),
        (4, 10, 16)
    ]

    for shape in test_shapes:

        x = torch.randn(*shape)

        output = block(x)

        assert output.shape == shape
