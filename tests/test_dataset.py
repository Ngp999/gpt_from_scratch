import pytest
import torch

from data.dataset import get_batch


def test_batch_shapes():
    data = torch.arange(100)

    x, y = get_batch(
        data,
        batch_size=4,
        block_size=8
    )

    assert x.shape == (4, 8)
    assert y.shape == (4, 8)


def test_target_is_shifted_by_one():
    data = torch.arange(100)

    x, y = get_batch(
        data,
        batch_size=4,
        block_size=8
    )

    assert torch.equal(y[:, :-1], x[:, 1:])


def test_short_dataset_raises_error():
    data = torch.arange(5)

    with pytest.raises(ValueError):
        get_batch(
            data,
            batch_size=2,
            block_size=8
        )