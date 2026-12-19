package ga_toolbox.interfaces;

public interface IChromosome {
    Object[] getGenes();

    void setGenes(Object[] genes);

    double getFitness();

    void setFitness(double fitness);

    IChromosome copy();

    IChromosome createNew(Object[] genes);
}
