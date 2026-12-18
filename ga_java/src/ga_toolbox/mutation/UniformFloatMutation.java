package ga_toolbox.mutation;

import ga_toolbox.interfaces.IChromosome;
import java.util.Random;

public class UniformFloatMutation implements IMutation {
    private double mutationRate;
    private double minVal;
    private double maxVal;
    private Random random;


    public UniformFloatMutation(double mutationRate, double minVal, double maxVal) {
        this.mutationRate = mutationRate;
        this.minVal = minVal;
        this.maxVal = maxVal;
        this.random = new Random();
    }

    @Override
    public void mutate(IChromosome chromosome) {
        Object[] genes = chromosome.getGenes();

        for (int i = 0; i < genes.length; i++) {
            if (random.nextDouble() < mutationRate) {
                double newValue = minVal + (random.nextDouble() * (maxVal - minVal));
                genes[i] = newValue;
            }
        }

        chromosome.setGenes(genes);
    }
}