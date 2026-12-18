import numpy as np


class MeanSquaredError:
    name = "mse"

    def __call__(self, predictions, targets):
        return float(np.mean((predictions - targets) ** 2))

    def derivative(self, predictions, targets):
        return 2.0 * (predictions - targets) / predictions.size


class BinaryCrossEntropy:
    name = "binary_crossentropy"

    def __call__(self, predictions, targets):
        predictions = np.clip(predictions, 1e-12, 1.0 - 1e-12)
        return float(-np.mean(
            targets * np.log(predictions)
            + (1.0 - targets) * np.log(1.0 - predictions)
        ))

    def derivative(self, predictions, targets):
        predictions = np.clip(predictions, 1e-12, 1.0 - 1e-12)
        return (
            -(targets / predictions - (1.0 - targets) / (1.0 - predictions))
            / predictions.size
        )


LOSSES = {
    "mse": MeanSquaredError,
    "binary_crossentropy": BinaryCrossEntropy,
    "bce": BinaryCrossEntropy,
}


def get_loss(name):
    name = name.lower()
    if name not in LOSSES:
        raise ValueError(
            f"Unknown loss '{name}'. Choose from {sorted(LOSSES)}"
        )
    return LOSSES[name]()
