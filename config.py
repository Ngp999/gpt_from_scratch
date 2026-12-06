
# Model configuration

MODEL_CONFIG = {
    "embedding_dim": 64,
    "num_heads": 4,
    "num_layers": 2,
    "max_seq_length": 16,
}

# Training configuration

TRAIN_CONFIG = {
    "batch_size": 2,
    "block_size": 16,
    "learning_rate": 1e-3,
    "max_iterations": 500,
    "eval_interval": 50,
    "train_split": 0.8,
}
