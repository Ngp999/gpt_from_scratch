import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import MODEL_CONFIG, TRAIN_CONFIG

import torch
import torch.nn as nn

from config import MODEL_CONFIG, TRAIN_CONFIG
from model.gpt import GPTLanguageModel
from data.tokenizer import CharacterTokenizer
from data.dataset import get_batch


# ==========================================
# Evaluation Function
# ==========================================

@torch.no_grad()
def estimate_loss(
    model,
    train_data,
    val_data,
    batch_size,
    block_size,
    device,
    eval_iters=10,
):
    """Estimate average loss on the training and validation splits."""

    was_training = model.training
    model.eval()

    results = {}

    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):
            x, y = get_batch(
                data,
                batch_size,
                block_size,
                device,
            )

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

    # Restore the mode the model was in before evaluation.
    model.train(was_training)

    return results


# ==========================================
# Training Function
# ==========================================

def train():

    # --------------------------------------
    # 1. Read training text
    # --------------------------------------

    with open("data/input.txt", "r", encoding="utf-8") as file:
        text = file.read()

    if not text:
        raise ValueError("data/input.txt is empty.")

    # --------------------------------------
    # 2. Initialize tokenizer and encode data
    # --------------------------------------

    tokenizer = CharacterTokenizer(text)
    data = tokenizer.encode(text)

    # --------------------------------------
    # 3. Train / validation split
    # --------------------------------------

    train_split = TRAIN_CONFIG["train_split"]
    split_index = int(train_split * len(data))

    train_data = data[:split_index]
    val_data = data[split_index:]

    print("Training data size:", len(train_data))
    print("Validation data size:", len(val_data))

    # --------------------------------------
    # 4. Device configuration
    # --------------------------------------

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    train_data = train_data.to(device)
    val_data = val_data.to(device)

    batch_size = TRAIN_CONFIG["batch_size"]
    block_size = TRAIN_CONFIG["block_size"]
    eval_iters = 10

    if len(train_data) <= block_size:
        raise ValueError(
            "Training dataset must contain more tokens than block_size."
        )

    if len(val_data) <= block_size:
        raise ValueError(
            "Validation dataset must contain more tokens than block_size."
        )

    if block_size > MODEL_CONFIG["max_seq_length"]:
        raise ValueError(
            "block_size cannot exceed the model's max_seq_length."
        )

    # --------------------------------------
    # 5. Initialize GPT model
    # --------------------------------------

    model = GPTLanguageModel(
        vocab_size=tokenizer.vocab_size,
        **MODEL_CONFIG,
    ).to(device)

    print("Model initialized successfully!")

    # --------------------------------------
    # 6. Loss function and optimizer
    # --------------------------------------

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN_CONFIG["learning_rate"],
    )

    # --------------------------------------
    # 7. Training loop
    # --------------------------------------

    model.train()

    for iteration in range(TRAIN_CONFIG["max_iterations"]):

        x, y = get_batch(
            train_data,
            batch_size,
            block_size,
            device,
        )

        # Forward pass
        logits = model(x)
        batch_size_actual, seq_length, vocab_size = logits.shape

        # CrossEntropyLoss expects (N, C) logits and (N,) targets.
        logits = logits.reshape(
            batch_size_actual * seq_length,
            vocab_size,
        )
        targets = y.reshape(batch_size_actual * seq_length)

        loss = criterion(logits, targets)

        # Backpropagation and parameter update
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # ----------------------------------
        # 8. Periodic evaluation
        # ----------------------------------

        if iteration % TRAIN_CONFIG["eval_interval"] == 0:
            losses = estimate_loss(
                model=model,
                train_data=train_data,
                val_data=val_data,
                batch_size=batch_size,
                block_size=block_size,
                device=device,
                eval_iters=eval_iters,
            )

            print(
                f"Iteration: {iteration}, "
                f"Train Loss: {losses['train']:.4f}, "
                f"Validation Loss: {losses['val']:.4f}"
            )

    # --------------------------------------
    # 9. Save trained model checkpoint
    # --------------------------------------

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "vocab_size": tokenizer.vocab_size,
            **MODEL_CONFIG,
        },
        "train_config": TRAIN_CONFIG,
        "chars": tokenizer.chars,
    }

    torch.save(checkpoint, "gpt_model.pth")

    print("\nTraining completed!")
    print("Model saved successfully: gpt_model.pth")


# ==========================================
# Entry Point
# ==========================================

if __name__ == "__main__":
    train()
