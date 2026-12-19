package ga_toolbox.representation;

import ga_toolbox.interfaces.IChromosome;
import java.util.Arrays;

public class BinaryChromosome implements IChromosome {
    private Object[]genes;
    private double fitness;

    public BinaryChromosome(int length) {
        genes = new Object[length];
        for (int i = 0; i < length; i++) {
            genes[i] = Math.random() < 0.5 ? 0 : 1;
        }
    }

    public BinaryChromosome(Object[] genes) {
        this.genes = Arrays.copyOf(genes, genes.length);
    }

    @Override
    public Object[] getGenes() { return genes; }

    @Override
    public void setGenes(Object[] genes) { this.genes = genes; }

    @Override
    public double getFitness() { return fitness; }

    @Override
    public void setFitness(double fitness) { this.fitness = fitness; }

    @Override
    public IChromosome createNew(Object[] genes) {
        return new BinaryChromosome(genes);
    }

    @Override
    public IChromosome copy() {
        BinaryChromosome copy = new BinaryChromosome(this.genes);
        copy.setFitness(this.fitness);
        return copy;
    }
}
