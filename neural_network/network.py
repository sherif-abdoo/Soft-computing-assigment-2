import copy

import numpy as np

from neural_network.config import DEFAULT_CONFIG
from neural_network.layer import Layer


class Network:
    """A feed-forward neural network built from a config dict."""

    def __init__(self, config=None):
        # Fill missing keys from the default config
        self.config = copy.deepcopy(DEFAULT_CONFIG)
        if config is not None:
            self.config.update(copy.deepcopy(config))

        self.input_size = self.config["input_size"]
        self.learning_rate = self.config["learning_rate"]
        self.epochs = self.config["epochs"]
        self.batch_size = self.config["batch_size"]

        random_generator = np.random.default_rng(self.config["seed"])
        self.layers = self.build_layers(random_generator)

    def build_layers(self, random_generator):
        layers = []
        previous_size = self.input_size
        for layer_config in self.config["layers"]:
            layer = Layer(
                input_size=previous_size,
                output_size=layer_config["neurons"],
                activation_name=layer_config["activation"],
                random_generator=random_generator,
            )
            layers.append(layer)
            previous_size = layer_config["neurons"]
        return layers

    def forward(self, inputs):
        """Pass inputs through every layer and return the final output."""
        output = np.atleast_2d(np.asarray(inputs, dtype=float))
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def predict(self, inputs):
        """Raw network output (probabilities or regression values)."""
        return self.forward(inputs)

    def predict_classes(self, inputs):
        """Class labels: threshold 0.5 for one output, argmax for many."""
        outputs = self.predict(inputs)
        if outputs.shape[1] == 1:
            return (outputs >= 0.5).astype(int).ravel()
        return np.argmax(outputs, axis=1)

    def evaluate(self, inputs, targets, metric="accuracy"):
        """Score the network on data. metric: 'accuracy' or 'mse'."""
        targets = np.asarray(targets)

        if metric == "mse":
            outputs = self.predict(inputs)
            targets = targets.reshape(outputs.shape)
            return float(np.mean((outputs - targets) ** 2))

        if metric == "accuracy":
            predicted_labels = self.predict_classes(inputs)
            true_labels = to_labels(targets)
            return float(np.mean(predicted_labels == true_labels))

        raise ValueError("metric must be 'accuracy' or 'mse'")

    def summary(self):
        print("Network summary")
        total_parameters = 0
        for index, layer in enumerate(self.layers):
            parameters = layer.weights.size + layer.biases.size
            total_parameters += parameters
            print(f"  Layer {index + 1}: {layer}  params={parameters}")
        print(f"  Total params: {total_parameters}")
        print(f"  learning_rate={self.learning_rate}, epochs={self.epochs}, batch_size={self.batch_size}")


def to_labels(targets):
    """Turn targets into class labels (works for 0/1 columns and one-hot rows)."""
    targets = np.atleast_1d(targets)
    if targets.ndim == 2 and targets.shape[1] > 1:
        return np.argmax(targets, axis=1)
    return targets.ravel().astype(int)
