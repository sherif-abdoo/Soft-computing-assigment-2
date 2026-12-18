package ga_toolbox.mutation;

import ga_toolbox.interfaces.IChromosome;
import java.util.Random;

public class SwapMutation implements IMutation {
    private double mutationRate;
    private Random random;

    public SwapMutation(double mutationRate) {
        this.mutationRate = mutationRate;
        this.random = new Random();
    }

    @Override
    public void mutate(IChromosome chromosome) {
        if (random.nextDouble() < mutationRate) {
            Object[] genes = chromosome.getGenes();

            if (genes.length < 2) return;

            int idx1 = random.nextInt(genes.length);
            int idx2 = random.nextInt(genes.length);

            while (idx1 == idx2) {
                idx2 = random.nextInt(genes.length);
            }

            Object temp = genes[idx1];
            genes[idx1] = genes[idx2];
            genes[idx2] = temp;

            chromosome.setGenes(genes);
        }
    }
}