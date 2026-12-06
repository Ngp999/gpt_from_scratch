
import pytest
import torch

from model.gpt import GPTLanguageModel


@pytest.fixture
def model():

    return GPTLanguageModel(
        vocab_size=25,
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        max_seq_length=16
    )


def test_gpt_output_shape(model):

    input_ids = torch.randint(0, 25, (2, 8))

    logits = model(input_ids)

    assert logits.shape == (2, 8, 25)


def test_gpt_different_input_shapes(model):

    test_shapes = [
        (1, 4),
        (2, 8),
        (4, 16)
    ]

    for batch_size, seq_length in test_shapes:

        input_ids = torch.randint(
            0,
            25,
            (batch_size, seq_length)
        )

        logits = model(input_ids)

        assert logits.shape == (
            batch_size,
            seq_length,
            25
        )


def test_gpt_sequence_length_validation(model):

    input_ids = torch.randint(0, 25, (2, 17))

    with pytest.raises(ValueError):
        model(input_ids)


def test_gpt_gradient_flow(model):

    input_ids = torch.randint(0, 25, (2, 8))

    logits = model(input_ids)

    loss = logits.mean()

    loss.backward()

    assert model.token_embedding.weight.grad is not None

    assert model.position_embedding.weight.grad is not None

    assert model.lm_head.weight.grad is not None
