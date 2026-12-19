import numpy as np

ACTIVATIONS = ["sigmoid", "tanh", "relu"]
N_GENES = 5   # [num_layers, neurons1, neurons2, activation, learning_rate]


def decode(chromosome, input_size, output_size=1):
    g = np.clip(np.asarray(chromosome, dtype=float), 0.0, 1.0)
    n_hidden = 1 + int(round(g[0]))                          # 1 or 2 hidden layers
    neurons = [4 + int(round(g[1] * 28)), 4 + int(round(g[2] * 28))]   # 4..32
    activation = ACTIVATIONS[min(int(g[3] * 3), 2)]
    learning_rate = 10 ** (-3 + g[4] * 2.7)                  # ~0.001 .. 0.5
    layers = [{"neurons": neurons[i], "activation": activation} for i in range(n_hidden)]
    layers.append({"neurons": output_size, "activation": "sigmoid"})
    return {"input_size": input_size, "layers": layers,
            "learning_rate": float(learning_rate), "loss": "binary_crossentropy"}