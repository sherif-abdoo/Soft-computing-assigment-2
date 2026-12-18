package ga_toolbox.representation;

import ga_toolbox.interfaces.IChromosome;
import java.util.Arrays;
import java.util.Random;

public class IntegerChromosome implements IChromosome {
    private Object[] genes;
    private double fitness;
    private Random random;

    public IntegerChromosome(int length, int minVal, int maxVal) {
        this.genes = new Object[length];
        this.random = new Random();
        for (int i = 0; i < length; i++) {
            this.genes[i] = random.nextInt((maxVal - minVal) + 1) + minVal;
        }
        this.fitness = 0.0;
    }

    public IntegerChromosome(Object[] genes) {
        this.genes = Arrays.copyOf(genes, genes.length);
        this.random = new Random();
        this.fitness = 0.0;
    }

    @Override
    public Object[] getGenes() {
        return genes;
    }

    @Override
    public void setGenes(Object[] genes) {
        this.genes = genes;
    }

    @Override
    public double getFitness() {
        return fitness;
    }

    @Override
    public void setFitness(double fitness) {
        this.fitness = fitness;
    }

    @Override
    public IChromosome copy() {
        IntegerChromosome copy = new IntegerChromosome(this.genes);
        copy.setFitness(this.fitness);
        return copy;
    }

    @Override
    public IChromosome createNew(Object[] genes) {
        return new IntegerChromosome(genes);
    }
}