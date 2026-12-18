package ga_toolbox.mutation;

import ga_toolbox.interfaces.IChromosome;
import java.util.Random;

public class BitFlipMutation implements IMutation {
    private double mutationRate;
    private Random random;

    public BitFlipMutation(double mutationRate) {
        this.mutationRate = mutationRate;
        this.random = new Random();
    }

    @Override
    public void mutate(IChromosome chromosome) {
        Object[] genes = chromosome.getGenes();

        for (int i = 0; i < genes.length; i++) {
            if (random.nextDouble() < mutationRate) {
                int currentBit = (Integer) genes[i];
                genes[i] = (currentBit == 0) ? 1 : 0;
            }
        }

        chromosome.setGenes(genes);
    }
}