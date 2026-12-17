import numpy as np


class Activation:
    """Base class. Every activation has a forward and a derivative."""

    name = "base"

    def forward(self, z):
        raise NotImplementedError

    def derivative(self, z):
        # Derivative with respect to z (used later by backpropagation)
        raise NotImplementedError


class Sigmoid(Activation):
    name = "sigmoid"

    def forward(self, z):
        z = np.clip(z, -500, 500)  # avoid overflow in exp
        return 1.0 / (1.0 + np.exp(-z))

    def derivative(self, z):
        sigmoid_output = self.forward(z)
        return sigmoid_output * (1.0 - sigmoid_output)


class ReLU(Activation):
    name = "relu"

    def forward(self, z):
        return np.maximum(0.0, z)

    def derivative(self, z):
        return (z > 0).astype(float)


class Tanh(Activation):
    name = "tanh"

    def forward(self, z):
        return np.tanh(z)

    def derivative(self, z):
        return 1.0 - np.tanh(z) ** 2


class Linear(Activation):
    """No change to the input. Useful for regression outputs."""

    name = "linear"

    def forward(self, z):
        return z

    def derivative(self, z):
        return np.ones_like(z)


ACTIVATIONS = {
    "sigmoid": Sigmoid,
    "relu": ReLU,
    "tanh": Tanh,
    "linear": Linear,
}


def get_activation(name):
    """Return an activation object from its name, e.g. 'relu'."""
    name = name.lower()
    if name not in ACTIVATIONS:
        raise ValueError(f"Unknown activation '{name}'. Choose from {list(ACTIVATIONS)}")
    return ACTIVATIONS[name]()
