import numpy as np

from neural_network.activations import get_activation


class Layer:
    """A fully connected layer: output = activation(inputs @ weights + biases)."""

    def __init__(self, input_size, output_size, activation_name, random_generator):
        self.input_size = input_size
        self.output_size = output_size
        self.activation = get_activation(activation_name)

        self.weights = self.init_weights(random_generator)
        self.biases = np.zeros((1, output_size))

        # Saved during forward pass so backpropagation can use them
        self.last_inputs = None
        self.last_z = None
        self.last_output = None

    def init_weights(self, random_generator):
        # He init works best for ReLU, Xavier for sigmoid / tanh / linear
        if self.activation.name == "relu":
            scale = np.sqrt(2.0 / self.input_size)
        else:
            scale = np.sqrt(1.0 / self.input_size)
        return random_generator.normal(0.0, scale, (self.input_size, self.output_size))

    def forward(self, inputs):
        """inputs shape: (num_samples, input_size) -> (num_samples, output_size)"""
        self.last_inputs = inputs
        self.last_z = inputs @ self.weights + self.biases
        self.last_output = self.activation.forward(self.last_z)
        return self.last_output

    def __repr__(self):
        return f"Layer({self.input_size} -> {self.output_size}, {self.activation.name})"
