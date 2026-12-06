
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
    device="cpu"
):
    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero")

    model.eval()

    input_ids = tokenizer.encode(prompt).unsqueeze(0).to(device)

    print(prompt, end="", flush=True)

    with torch.no_grad():

        for _ in range(max_new_tokens):
            input_context = input_ids[:, -max_seq_length:]
            logits = model(input_context)
            logits = logits[:, -1, :]
            logits = logits / temperature
            probabilities = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )
            input_ids = torch.cat(
                (input_ids, next_token),
                dim=1
            )

            # Decode and immediately display the new character
            generated_character = tokenizer.decode(
                [next_token.item()]
            )

            print(generated_character, end="", flush=True)

    print()  # New line after generation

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
        prompt="What is the bias-variance tradeoff?",
        max_new_tokens=1000,
        max_seq_length=config["max_seq_length"],
        temperature=0.2,
        device=device,
    )

    print("\nGenerated text:")
    print(generated_text)


if __name__ == "__main__":
    main()
