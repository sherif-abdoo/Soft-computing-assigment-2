# Default architecture and hyperparameters.
# Copy this dict and change values to build a different network.

DEFAULT_CONFIG = {
    "input_size": 2,
    "layers": [
        {"neurons": 4, "activation": "tanh"},     # hidden layer
        {"neurons": 1, "activation": "sigmoid"},  # output layer
    ],
    "learning_rate": 0.1,
    "epochs": 1000,
    "batch_size": 4,
    "loss": "mse",
    "seed": 42,
}
