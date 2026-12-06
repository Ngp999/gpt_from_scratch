
import torch

from model.attention import MultiHeadAttention


def test_attention_output_shape():

    batch_size = 2
    seq_length = 4
    embedding_dim = 8
    num_heads = 2

    x = torch.randn(
        batch_size,
        seq_length,
        embedding_dim
    )

    attention = MultiHeadAttention(
        embedding_dim,
        num_heads
    )

    output = attention(x)

    assert output.shape == (
        batch_size,
        seq_length,
        embedding_dim
    )


def test_attention_gradient_flow():

    x = torch.randn(2, 4, 8, requires_grad=True)

    attention = MultiHeadAttention(
        embedding_dim=8,
        num_heads=2
    )

    output = attention(x)

    loss = output.mean()

    loss.backward()

    assert x.grad is not None
    assert attention.query.weight.grad is not None
    assert attention.key.weight.grad is not None
    assert attention.value.weight.grad is not None


def test_causal_masking():

    torch.manual_seed(42)

    attention = MultiHeadAttention(
        embedding_dim=8,
        num_heads=2
    )

    attention.eval()

    x1 = torch.randn(1, 4, 8)

    # Change only the last token
    x2 = x1.clone()
    x2[:, 3, :] = torch.randn(1, 8)

    output1 = attention(x1)
    output2 = attention(x2)

    # Earlier positions must not depend on future tokens
    assert torch.allclose(
        output1[:, :3, :],
        output2[:, :3, :],
        atol=1e-6
    )
