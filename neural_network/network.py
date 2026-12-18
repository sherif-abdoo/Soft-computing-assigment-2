import copy
import json
from pathlib import Path

import numpy as np

from neural_network.config import DEFAULT_CONFIG
from neural_network.layer import Layer
from neural_network.losses import get_loss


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
        self.loss = get_loss(self.config["loss"])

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

    def train(self, inputs, targets, verbose=False):
        """Train with mini-batch gradient descent and backpropagation."""
        inputs = np.atleast_2d(np.asarray(inputs, dtype=float))
        targets = np.asarray(targets, dtype=float)

        if inputs.shape[0] != targets.shape[0]:
            raise ValueError("inputs and targets must contain the same number of samples")
        if inputs.shape[1] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} input features, got {inputs.shape[1]}"
            )

        initial_outputs = self.forward(inputs)
        targets = targets.reshape(initial_outputs.shape)

        random_generator = np.random.default_rng(self.config["seed"])
        history = []

        for epoch in range(self.epochs):
            indices = random_generator.permutation(inputs.shape[0])

            for start in range(0, inputs.shape[0], self.batch_size):
                batch_indices = indices[start:start + self.batch_size]
                batch_inputs = inputs[batch_indices]
                batch_targets = targets[batch_indices]

                outputs = self.forward(batch_inputs)
                delta = self.loss.derivative(outputs, batch_targets)

                gradients = []
                for index in range(len(self.layers) - 1, -1, -1):
                    layer = self.layers[index]
                    delta = delta * layer.activation.derivative(layer.last_z)

                    weight_gradient = layer.last_inputs.T @ delta
                    bias_gradient = np.sum(delta, axis=0, keepdims=True)
                    gradients.append((index, weight_gradient, bias_gradient))

                    if index > 0:
                        delta = delta @ layer.weights.T

                for index, weight_gradient, bias_gradient in reversed(gradients):
                    layer = self.layers[index]
                    layer.weights -= self.learning_rate * weight_gradient
                    layer.biases -= self.learning_rate * bias_gradient

            epoch_loss = self.loss(self.forward(inputs), targets)
            history.append(epoch_loss)
            if verbose and (epoch == 0 or (epoch + 1) % 100 == 0):
                print(f"Epoch {epoch + 1}/{self.epochs}, loss={epoch_loss:.6f}")

        return history

    fit = train

    def save_model(self, file_path):
        """Save configuration and all weights/biases to an NPZ file."""
        path = Path(file_path)
        if path.suffix.lower() != ".npz":
            path = path.with_suffix(path.suffix + ".npz")

        values = {
            "config": np.array(json.dumps(self.config)),
        }
        for index, layer in enumerate(self.layers):
            values[f"weights_{index}"] = layer.weights
            values[f"biases_{index}"] = layer.biases

        np.savez(path, **values)
        return str(path)

    @classmethod
    def load_model(cls, file_path):
        """Load a network previously created with save_model."""
        path = Path(file_path)
        if path.suffix.lower() != ".npz" and not path.exists():
            candidate = path.with_suffix(path.suffix + ".npz")
            if candidate.exists():
                path = candidate

        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        with np.load(path, allow_pickle=False) as data:
            if "config" not in data:
                raise ValueError("Invalid model file: missing configuration")

            config = json.loads(str(data["config"].item()))
            network = cls(config)

            for index, layer in enumerate(network.layers):
                weight_key = f"weights_{index}"
                bias_key = f"biases_{index}"
                if weight_key not in data or bias_key not in data:
                    raise ValueError(
                        f"Invalid model file: missing parameters for layer {index}"
                    )

                weights = np.asarray(data[weight_key])
                biases = np.asarray(data[bias_key])
                if weights.shape != layer.weights.shape:
                    raise ValueError(
                        f"Invalid weight shape for layer {index}: "
                        f"expected {layer.weights.shape}, got {weights.shape}"
                    )
                if biases.shape != layer.biases.shape:
                    raise ValueError(
                        f"Invalid bias shape for layer {index}: "
                        f"expected {layer.biases.shape}, got {biases.shape}"
                    )

                layer.weights = weights.copy()
                layer.biases = biases.copy()

        return network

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
