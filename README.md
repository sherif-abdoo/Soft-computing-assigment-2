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

## Member 3: Neuro-genetic hybrid on Spambase

**Idea.** A Genetic Algorithm searches the neural network's hyperparameters.
A chromosome has 5 genes in [0, 1]; `hybrid/chromosome.py` decodes them into the
network config (hidden layers, neurons, activation, learning rate). The fitness
of a chromosome is the **validation accuracy** of a network trained with that
config. The best config found is then trained fully (1000 epochs) and evaluated
once on the test set.

**Integration.** The GA is the Assignment 1 toolbox (Java, `ga_java/src/ga_toolbox`),
used unchanged: Tournament selection (size 3), 2-point crossover (rate 0.8),
uniform mutation (rate 0.2), elitist replacement (2 elites), population 12,
8 generations. Because the toolbox is Java and the network is Python, they talk
through text lines over stdin/stdout:

- `HybridMain` (Java) runs the GA. For every chromosome it prints `EVAL g1 ... g5`.
- `hybrid/ga_adapter.py` (Python) trains a network with that config and sends back
  the validation accuracy.
- At the end Java prints `HIST` (best fitness per generation) and `BEST`.
- `PythonFitness` caches results so identical chromosomes are not trained twice.

**Requirements.** Python 3 + NumPy, and a JDK (`java` and `javac` on PATH).

**Compile (PowerShell, from the project root):**

```
javac -d ga_java/out (Get-ChildItem -Recurse -Filter *.java ga_java/src | ForEach-Object FullName)
```

**Run:**

```
python run_hybrid.py data/dataset.csv
```

**Results** (3 independent runs; the toolbox uses unseeded random numbers, so
runs differ):

| Run | Hidden layers (neurons) | Learning rate | Val. accuracy | Test accuracy |
|-----|-------------------------|---------------|---------------|---------------|
| 1   | 26                      | 0.064         | 0.9319        | 0.9304        |
| 2   | 22, 11                  | 0.285         | 0.9398        | 0.9256        |
| 3   | 27, 18                  | 0.010         | 0.9398        | 0.9241        |
| Mean |                        |               | 0.9372        | 0.9267        |

Raw outputs: `results_hybrid_run1.txt`, `results_hybrid_run2.txt`, `results_hybrid_run3.txt`.

**Notes.** Different runs found different architectures with similar test
accuracy, so Spambase is not very sensitive to these hyperparameters. The
reported best fitness is the best chromosome ever evaluated, which can be higher
than the best of the final population. Validation accuracy is slightly
optimistic because the GA selects on it, so test accuracy is the reported result.