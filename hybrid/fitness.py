from neural_network import Network
from hybrid.chromosome import decode


def make_fitness(train, val, epochs=150, batch_size=32, seed=42):
    (Xtr, ytr), (Xva, yva) = train, val

    def fitness(chromosome):
        config = decode(chromosome, input_size=Xtr.shape[1])
        config.update({"epochs": epochs, "batch_size": batch_size, "seed": seed})
        network = Network(config)
        network.train(Xtr, ytr.reshape(-1, 1))
        return network.evaluate(Xva, yva.reshape(-1, 1), "accuracy")

    return fitness