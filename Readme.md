# GPT from Scratch

A small decoder-only GPT language model implemented in PyTorch to understand the core mechanics of Transformer-based language models, from tokenization and causal self-attention to training and autoregressive text generation.

> **Project scope:** This is an educational, character-level GPT implementation trained on a small text corpus. It demonstrates the end-to-end workflow, but it is not a pretrained or production-scale language model.

## Features

- Character-level tokenizer with encode/decode support
- Token and positional embeddings
- Causal multi-head self-attention
- Position-wise feed-forward network
- Transformer blocks
- Decoder-only GPT language model
- Train/validation split and cross-entropy training
- AdamW optimizer
- Model checkpoint saving and loading
- Autoregressive text generation with temperature sampling
- Unit tests for model components, tokenizer, and dataset batching
- CPU/CUDA device selection

## Project structure

```text
gpt_from_scratch/
├── config.py
├── data/
│   ├── input.txt
│   ├── tokenizer.py
│   └── dataset.py
├── generation/
│   └── generate.py
├── model/
│   ├── attention.py
│   ├── feed_forward.py
│   ├── transformer_block.py
│   └── gpt.py
├── notebooks/
│   └── MultiHeadAttention Class.ipynb
├── tests/
│   ├── test_attention.py
│   ├── test_transformer_block.py
│   ├── test_gpt.py
│   ├── test_tokenizer.py
│   └── test_dataset.py
├── training/
│   └── train.py
├── gpt_model.pth
├── requirements.txt
└── README.md
```

The checkpoint `gpt_model.pth` is generated after training. It does not need to be committed to GitHub unless you intentionally want to distribute the trained weights.

## Architecture

The model follows a decoder-only Transformer architecture:

```text
Input text
    │
    ▼
Character tokenizer
    │
    ▼
Token IDs
    │
    ▼
Token embeddings + positional embeddings
    │
    ▼
Transformer block × num_layers
    │
    ├── Causal multi-head self-attention
    ├── Residual connection + layer normalization
    ├── Feed-forward network
    └── Residual connection + layer normalization
    │
    ▼
Language-model output head
    │
    ▼
Logits over vocabulary
    │
    ▼
Next-character prediction
```

For a batch of token IDs with shape `(B, T)`:

| Stage | Typical output shape | Meaning |
|---|---:|---|
| Input token IDs | `(B, T)` | Batch of token sequences |
| Token embeddings | `(B, T, E)` | `E`-dimensional token representations |
| Positional embeddings | `(T, E)` | Position information added to token embeddings |
| Transformer blocks | `(B, T, E)` | Contextual representations |
| Language-model head | `(B, T, V)` | Logits for each vocabulary token at each position |

Where:

- `B` = batch size
- `T` = sequence length
- `E` = embedding dimension
- `V` = vocabulary size

Causal masking prevents a position from attending to future positions. This makes next-token prediction possible without allowing the model to see the answer in advance.

## Configuration

Model and training hyperparameters are centralized in `config.py`.

Current configuration:

| Parameter | Value | Description |
|---|---:|---|
| `embedding_dim` | 64 | Token representation dimension |
| `num_heads` | 4 | Number of attention heads |
| `num_layers` | 2 | Number of Transformer blocks |
| `max_seq_length` | 16 | Maximum model context length |
| `batch_size` | 2 | Sequences per training batch |
| `block_size` | 16 | Tokens per training sequence |
| `learning_rate` | 0.001 | AdamW learning rate |
| `max_iterations` | 500 | Training iterations |
| `eval_interval` | 50 | Evaluate train/validation loss every N iterations |
| `train_split` | 0.8 | Fraction of tokens used for training |

The training `block_size` must not exceed the model's `max_seq_length`.

## Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd gpt_from_scratch
```

### 2. Create and activate a virtual environment

For Linux/WSL:

```bash
python -m venv .venv
source .venv/bin/activate
```

If you use Conda, activate your existing environment instead.

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The project uses PyTorch. Install a PyTorch build compatible with your machine and CUDA setup if it is not already specified appropriately in `requirements.txt`.

## Prepare the training data

Place your plain-text training corpus in:

```text
data/input.txt
```

The character-level tokenizer builds its vocabulary from the text supplied to it. The training and generation scripts use the same vocabulary saved in the checkpoint.

For this implementation, the prompt used during generation must contain only characters present in the training vocabulary.

## Train the model

Run from the project root:

```bash
python training/train.py
```

The training script:

1. Reads `data/input.txt`.
2. Builds the character vocabulary and encodes the text.
3. Splits the encoded data into training and validation portions.
4. Selects CUDA when available, otherwise CPU.
5. Samples input/target batches, where targets are shifted by one character.
6. Runs the forward pass and calculates cross-entropy loss.
7. Updates model parameters using AdamW.
8. Periodically estimates training and validation loss.
9. Saves the model checkpoint as `gpt_model.pth`.

The checkpoint contains the model state dictionary, model configuration, training configuration, and tokenizer characters.

## Generate text

After training, run:

```bash
python generation/generate.py
```

The generation script loads the checkpoint, reconstructs the tokenizer and model, loads the trained weights, and generates text from the configured prompt.

Generation is autoregressive:

1. Encode the prompt into token IDs.
2. Pass the current context through the model.
3. Select the logits at the final sequence position.
4. Divide logits by the temperature.
5. Apply softmax to obtain probabilities.
6. Sample the next token.
7. Append it to the context and repeat.

The `temperature` parameter controls sampling randomness:

- Lower temperature generally makes sampling more conservative.
- Higher temperature generally makes sampling more varied.
- Temperature must be greater than zero.

The model uses only the most recent `max_seq_length` tokens as context.

## Run tests

Run the complete test suite from the project root:

```bash
python -m pytest tests/ -v
```

The tests cover the model components, output shapes, gradient flow, causal attention behavior, tokenizer round-tripping, and dataset batching behavior.

## Limitations

- **Character-level tokenization:** The model predicts individual characters rather than subword or word tokens.
- **Small model:** The current configuration uses a small embedding dimension and only two Transformer blocks.
- **Small training corpus:** The model can memorize or repeat patterns and may produce incoherent text.
- **Short context:** The configured context window is only 16 tokens.
- **No pretrained weights:** The model is trained from scratch on the local text file.
- **Educational implementation:** It does not include the infrastructure, scale, evaluation, safety systems, or optimization techniques required for a production LLM.

Generated output should therefore be interpreted as evidence that the training and inference pipeline works, not as a measure of GPT-level language capability.

## Possible next improvements

- Add dropout and weight tying where appropriate.
- Add top-k and top-p sampling.
- Track and save the best validation-loss checkpoint.
- Save optimizer state and training iteration to support resuming training.
- Add a subword tokenizer such as BPE.
- Train on a larger and better-curated corpus.
- Add experiment tracking and reproducible random seeds.
- Add perplexity evaluation and sample-generation comparisons.
- Profile training and generation performance.

## Learning objectives

This project is intended to build practical understanding of:

- Tensor shapes and embedding representations
- Query, key, and value projections
- Scaled dot-product attention
- Causal masking and multi-head attention
- Residual connections and layer normalization
- Feed-forward networks
- Next-token prediction and cross-entropy loss
- Backpropagation and optimizer updates
- Checkpointing and autoregressive inference

---

## License

Add a license file before publishing this repository if you want to specify how others may use, modify, and distribute the code.
