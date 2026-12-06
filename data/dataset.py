import torch


def get_batch(data, batch_size, block_size, device="cpu"):

    if len(data) <= block_size:
        raise ValueError(
            "Dataset length must be greater than block_size"
        )

    start_indices = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        data[i : i + block_size]
        for i in start_indices
    ])

    y = torch.stack([
        data[i + 1 : i + block_size + 1]
        for i in start_indices
    ])

    return x.to(device), y.to(device)