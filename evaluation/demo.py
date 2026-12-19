
import ast
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neural_network import Network
from hybrid.data import prepare
from evaluation.metrics import all_metrics
from evaluation.experiments import parse_hybrid_file, HYBRID_FILES, describe

train, val, test = prepare(str(ROOT / "data" / "dataset.csv"))
config, _, _, _ = parse_hybrid_file(HYBRID_FILES[0])   # best config of GA run 1

print("== 1. Best configuration found by the GA ==")
print(describe(config))

print("\n== 2. Training the network (1000 epochs) ==")
net = Network(config)
history = net.train(train[0], train[1].reshape(-1, 1))
print(f"loss: first epoch {history[0]:.4f} -> last epoch {history[-1]:.4f}")

print("\n== 3. Evaluation on the test set ==")
metrics = all_metrics(test[1], net.predict_classes(test[0]))
for key in ("accuracy", "precision", "recall", "f1"):
    print(f"{key:<10}{metrics[key]:.4f}")
print(f"confusion: TP={metrics['tp']} FP={metrics['fp']} TN={metrics['tn']} FN={metrics['fn']}")

print("\n== 4. Predictions on 8 test emails ==")
probs = net.predict(test[0][:8]).ravel()
print(f"{'#':<3}{'actual':<10}{'predicted':<11}{'P(spam)':<8}")
for i, p in enumerate(probs):
    actual = "spam" if test[1][i] == 1 else "not spam"
    predicted = "spam" if p >= 0.5 else "not spam"
    print(f"{i:<3}{actual:<10}{predicted:<11}{p:.3f}")

print("\n== 5. Save and reload the model ==")
path = net.save_model(ROOT / "member4" / "results" / "demo_model.npz")
loaded = Network.load_model(path)
identical = np.allclose(net.predict(test[0]), loaded.predict(test[0]))
print(f"saved to {Path(path).name}; predictions identical after reload: {identical}")
