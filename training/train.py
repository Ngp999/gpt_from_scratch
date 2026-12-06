import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn

from config import MODEL_CONFIG, TRAIN_CONFIG
from model.gpt import GPTLanguageModel
from data.tokenizer import CharacterTokenizer
from data.dataset import get_batch


def autocast_context(device, enabled):
    """Return an autocast context; mixed precision is enabled only on CUDA."""
    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=enabled,
    )


@torch.no_grad()
def estimate_loss(
    model,
    train_data,
    val_data,
    batch_size,
    block_size,
    device,
    eval_iters=10,
    use_amp=False,
):
    """Estimate mean loss on train and validation splits."""
    was_training = model.training
    model.eval()

    results = {}

    for split, split_data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):
            x, y = get_batch(
                split_data,
                batch_size,
                block_size,
                device,
            )

            with autocast_context(device, use_amp):
                logits = model(x)
                batch_size_actual, seq_length, vocab_size = logits.shape
                logits = logits.reshape(
                    batch_size_actual * seq_length,
                    vocab_size,
                )
                targets = y.reshape(batch_size_actual * seq_length)
                loss = nn.functional.cross_entropy(logits, targets)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train(was_training)
    return results


def train():
    # 1. Load text and build character vocabulary
    data_path = PROJECT_ROOT / "data" / "input.txt"
    with open(data_path, "r", encoding="utf-8") as file:
        text = file.read()

    if not text:
        raise ValueError(f"Training file is empty: {data_path}")

    tokenizer = CharacterTokenizer(text)
    data = tokenizer.encode(text)

    # 2. Chronological train/validation split
    train_split = TRAIN_CONFIG["train_split"]
    if not 0.0 < train_split < 1.0:
        raise ValueError("train_split must be between 0 and 1")

    split_index = int(train_split * len(data))
    train_data = data[:split_index]  # Keep corpus on CPU; batches move to GPU.
    val_data = data[split_index:]

    batch_size = TRAIN_CONFIG["batch_size"]
    block_size = TRAIN_CONFIG["block_size"]
    grad_accum_steps = TRAIN_CONFIG["gradient_accumulation_steps"]
    eval_iters = TRAIN_CONFIG.get("eval_iters", 10)

    if len(train_data) <= block_size:
        raise ValueError("Training split must contain more tokens than block_size.")
    if len(val_data) <= block_size:
        raise ValueError("Validation split must contain more tokens than block_size.")
    if block_size > MODEL_CONFIG["max_seq_length"]:
        raise ValueError("block_size cannot exceed max_seq_length.")
    if grad_accum_steps < 1:
        raise ValueError("gradient_accumulation_steps must be at least 1.")

    # 3. Device and precision
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    print(f"Device: {device}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Training tokens: {len(train_data):,}")
    print(f"Validation tokens: {len(val_data):,}")
    print(f"AMP enabled: {use_amp}")
    print(
        "Effective batch size:",
        batch_size * grad_accum_steps,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        print(
            f"GPU: {torch.cuda.get_device_name(device)} "
            f"({torch.cuda.get_device_properties(device).total_memory / 1024**3:.2f} GiB)"
        )

    # 4. Initialize model
    model = GPTLanguageModel(
        vocab_size=tokenizer.vocab_size,
        **MODEL_CONFIG,
    ).to(device)

    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {parameter_count:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN_CONFIG["learning_rate"],
    )

    # FP16 gradients need scaling to reduce underflow.
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 5. Training loop. One iteration means one optimizer update.
    model.train()
    optimizer.zero_grad(set_to_none=True)

    max_iterations = TRAIN_CONFIG["max_iterations"]
    eval_interval = TRAIN_CONFIG["eval_interval"]
    max_grad_norm = TRAIN_CONFIG.get("max_grad_norm", 1.0)

    for iteration in range(max_iterations):
        accumulated_loss = 0.0

        for _ in range(grad_accum_steps):
            x, y = get_batch(
                train_data,
                batch_size,
                block_size,
                device,
            )

            with autocast_context(device, use_amp):
                logits = model(x)
                batch_size_actual, seq_length, vocab_size = logits.shape
                logits = logits.reshape(
                    batch_size_actual * seq_length,
                    vocab_size,
                )
                targets = y.reshape(batch_size_actual * seq_length)
                loss = nn.functional.cross_entropy(logits, targets)
                scaled_loss = loss / grad_accum_steps

            scaler.scale(scaled_loss).backward()
            accumulated_loss += loss.detach().item()

        # Unscale before clipping, then update once per accumulated batch.
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if iteration % eval_interval == 0:
            losses = estimate_loss(
                model=model,
                train_data=train_data,
                val_data=val_data,
                batch_size=batch_size,
                block_size=block_size,
                device=device,
                eval_iters=eval_iters,
                use_amp=use_amp,
            )

            average_microbatch_loss = accumulated_loss / grad_accum_steps
            print(
                f"Step: {iteration:5d} | "
                f"Batch loss: {average_microbatch_loss:.4f} | "
                f"Train loss: {losses['train']:.4f} | "
                f"Val loss: {losses['val']:.4f}"
            )

            if device.type == "cuda":
                peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
                print(f"Peak allocated GPU memory: {peak_gb:.2f} GiB")

    # 6. Save model and enough metadata to reconstruct it later
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "vocab_size": tokenizer.vocab_size,
            **MODEL_CONFIG,
        },
        "train_config": TRAIN_CONFIG,
        "chars": tokenizer.chars,
    }

    checkpoint_path = PROJECT_ROOT / "gpt_model.pth"
    torch.save(checkpoint, checkpoint_path)

    print("\nTraining completed.")
    print(f"Checkpoint saved to: {checkpoint_path}")

    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
        print(f"Final peak allocated GPU memory: {peak_gb:.2f} GiB")


if __name__ == "__main__":
    train()
