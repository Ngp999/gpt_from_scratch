
import torch


class CharacterTokenizer:

    def __init__(self, text):

        # Build vocabulary
        self.chars = sorted(list(set(text)))

        self.vocab_size = len(self.chars)

        # Character-to-index mapping
        self.stoi = {
            ch: i for i, ch in enumerate(self.chars)
        }

        # Index-to-character mapping
        self.itos = {
            i: ch for ch, i in self.stoi.items()
        }

    def encode(self, text):

        return torch.tensor(
            [self.stoi[ch] for ch in text],
            dtype=torch.long
        )

    def decode(self, token_ids):

        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()

        return ''.join(
            self.itos[token_id] for token_id in token_ids
        )
