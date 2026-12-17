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

### Notes for Member 2 (training)
- Each `Layer` saves `last_inputs`, `last_z` and `last_output` during `forward()`.
- Each activation has `derivative(z)` for backpropagation.
- Update `layer.weights` and `layer.biases` directly.
- `network.config` holds everything needed to rebuild the network when saving.

### Notes for Member 3 (GA)
- A chromosome can be turned into a config dict (neurons, activations, learning rate, ...)
  and passed to `Network(config)`. Missing keys come from `DEFAULT_CONFIG`.
