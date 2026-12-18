import sys
from hybrid.data import prepare
from hybrid.neuro_genetic import run_neuro_genetic

train, val, test = prepare(sys.argv[1] if len(sys.argv) > 1 else "data/dataset.csv")
network, config, best_val, history = run_neuro_genetic(train, val)

print("Best config found by GA:", config)
print("GA best validation accuracy:", round(best_val, 4))
print("Test accuracy:", round(network.evaluate(test[0], test[1].reshape(-1, 1), "accuracy"), 4))
print("GA progress (best per generation):", [round(h, 3) for h in history])
network.save_model("best_hybrid_model.npz")