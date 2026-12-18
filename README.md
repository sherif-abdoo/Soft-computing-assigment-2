# Soft Computing Project: Hybrid NN + GA

## Folder structure

```
neural_network/
    activations.py   # Sigmoid, ReLU, Tanh, Linear (forward + derivative)
    layer.py         # Layer: weights, biases, forward pass
    network.py       # Network: built from a config, predict(), evaluate()
    config.py        # DEFAULT_CONFIG (architecture + hyperparameters)
```

Needs Python 3 and NumPy.

## Part 1, Member 1: neural network core

```python
from neural_network import Network

config = {
    "input_size": 2,
    "layers": [
        {"neurons": 4, "activation": "tanh"},
        {"neurons": 1, "activation": "sigmoid"},
    ],
    "learning_rate": 0.1,
    "epochs": 1000,
    "batch_size": 4,
    "seed": 42,
}
network = Network(config)
network.predict(inputs)                         # raw outputs
network.predict_classes(inputs)                 # 0/1, or argmax for many outputs
network.evaluate(inputs, targets, "accuracy")   # or "mse"
```

## Member 2: loss functions and training

Member 2 is responsible for loss functions, mini-batch training, backpropagation,
model saving/loading, and the XOR verification example.

```python
from neural_network import Network

inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]
targets = [[0], [1], [1], [0]]

config = {
    "input_size": 2,
    "layers": [
        {"neurons": 4, "activation": "tanh"},
        {"neurons": 1, "activation": "sigmoid"},
    ],
    "learning_rate": 0.5,
    "epochs": 5000,
    "batch_size": 4,
    "loss": "binary_crossentropy",
    "seed": 42,
}

network = Network(config)
history = network.train(inputs, targets, verbose=True)
print(network.predict(inputs))
print(network.evaluate(inputs, targets, "accuracy"))
network.save_model("xor_model.npz")

loaded = Network.load_model("xor_model.npz")
print(loaded.predict(inputs))
```

### Notes for Member 2 (training)
- Each `Layer` saves `last_inputs`, `last_z` and `last_output` during `forward()`.
- Each activation has `derivative(z)` for backpropagation.
- Update `layer.weights` and `layer.biases` directly.
- `network.config` holds everything needed to rebuild the network when saving.

### Notes for Member 3 (GA)
- A chromosome can be turned into a config dict (neurons, activations, learning rate, ...)
  and passed to `Network(config)`. Missing keys come from `DEFAULT_CONFIG`.
