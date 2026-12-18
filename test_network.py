import tempfile
from pathlib import Path

import numpy as np

from neural_network import Network


def test_xor_training_and_reload():
    inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    targets = np.array([[0], [1], [1], [0]], dtype=float)

    network = Network({
        "input_size": 2,
        "layers": [
            {"neurons": 8, "activation": "tanh"},
            {"neurons": 1, "activation": "sigmoid"},
        ],
        "learning_rate": 0.5,
        "epochs": 3000,
        "batch_size": 4,
        "loss": "binary_crossentropy",
        "seed": 42,
    })

    history = network.train(inputs, targets)
    assert history[-1] < 0.05
    assert network.evaluate(inputs, targets, "accuracy") == 1.0

    with tempfile.TemporaryDirectory() as directory:
        model_path = Path(directory) / "xor_model.npz"
        network.save_model(model_path)
        loaded = Network.load_model(model_path)

        before = network.predict(inputs)
        after = loaded.predict(inputs)
        np.testing.assert_allclose(before, after, rtol=0.0, atol=1e-12)
        assert loaded.evaluate(inputs, targets, "accuracy") == 1.0
