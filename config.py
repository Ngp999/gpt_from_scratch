TRAIN_CONFIG = {
    "batch_size": 2,
    "block_size": 256,
    "learning_rate": 3e-4,

    "max_iterations": 20000,
    "eval_interval": 200,
    "train_split": 0.9,

    "gradient_accumulation_steps": 2,
    "max_grad_norm": 1.0,
    "eval_iters": 10,
}

MODEL_CONFIG = {
    "embedding_dim": 256,
    "num_heads": 4,
    "num_layers": 4,
    "max_seq_length": 256,
}