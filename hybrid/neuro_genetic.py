from neural_network import Network
from hybrid.chromosome import decode, N_GENES
from hybrid.fitness import make_fitness
from hybrid.ga_adapter import run_ga

def run_neuro_genetic(train, val, pop_size=12, generations=8, final_epochs=1000, seed=42):
    best, best_fit, history = run_ga(make_fitness(train, val), n_genes=N_GENES,
                                     pop_size=pop_size, generations=generations, seed=seed)
    Xtr, ytr = train
    config = decode(best, input_size=Xtr.shape[1])
    config.update({"epochs": final_epochs, "batch_size": 32, "seed": seed})
    network = Network(config)
    network.train(Xtr, ytr.reshape(-1, 1))
    return network, config, best_fit, history