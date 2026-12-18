package ga_toolbox.crossover;

import ga_toolbox.interfaces.IChromosome;

public interface ICrossover {
    IChromosome[] crossover(IChromosome parent1, IChromosome parent2);
}
