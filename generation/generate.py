
import sys
from pathlib import Path

import torch

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from model.gpt import GPTLanguageModel
from data.tokenizer import CharacterTokenizer


def generate_text(
    model,
    tokenizer,
    prompt,
    max_new_tokens,
    max_seq_length,
    temperature=1.0,
    device="cpu",
):
    """Generate text autoregressively using the trained GPT model."""

    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero")

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")

    if not prompt:
        raise ValueError("Prompt cannot be empty")

    model.eval()

    # Encode prompt
    input_ids = tokenizer.encode(prompt).unsqueeze(0).to(device)

    with torch.no_grad():

        for _ in range(max_new_tokens):

            # Keep only the last context window
            input_context = input_ids[:, -max_seq_length:]

            # Forward pass
            logits = model(input_context)

            # Get predictions for the last position
            logits = logits[:, -1, :]

            # Apply temperature
            logits = logits / temperature

            # Convert logits to probabilities
            probabilities = torch.softmax(logits, dim=-1)

            # Sample next token
            next_token = torch.multinomial(
                probabilities,
                num_samples=1,
            )

            # Append generated token
            input_ids = torch.cat(
                (input_ids, next_token),
                dim=1,
            )

    return tokenizer.decode(input_ids[0])


def main():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --------------------------------------
    # 1. Load checkpoint
    # --------------------------------------

    checkpoint_path = PROJECT_ROOT / "gpt_model.pth"

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    config = checkpoint["model_config"]

    # --------------------------------------
    # 2. Reconstruct tokenizer
    # --------------------------------------

    tokenizer = CharacterTokenizer(
        "".join(checkpoint["chars"])
    )

    # --------------------------------------
    # 3. Reconstruct model
    # --------------------------------------

    model = GPTLanguageModel(**config).to(device)

    # Load trained weights
    model.load_state_dict(checkpoint["model_state_dict"])

    print("Model loaded successfully!")
    print("Using device:", device)

    # --------------------------------------
    # 4. Generate text
    # --------------------------------------

    generated_text = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt="I love",
        max_new_tokens=100,
        max_seq_length=config["max_seq_length"],
        temperature=0.8,
        device=device,
    )

    print("\nGenerated text:")
    print(generated_text)


if __name__ == "__main__":
    main()
