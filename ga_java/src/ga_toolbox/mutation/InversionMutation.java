package ga_toolbox.mutation;

import ga_toolbox.interfaces.IChromosome;
import java.util.Random;

/** Reverses a random segment of the chromosome. Keeps permutations valid. */
public class InversionMutation implements IMutation {
    private double mutationRate;
    private Random random;

    public InversionMutation(double mutationRate) {
        this.mutationRate = mutationRate;
        this.random = new Random();
    }

    @Override
    public void mutate(IChromosome chromosome) {
        if (random.nextDouble() >= mutationRate) return;
        Object[] genes = chromosome.getGenes();
        if (genes.length < 2) return;

        int i = random.nextInt(genes.length);
        int j = random.nextInt(genes.length);
        if (i > j) { int t = i; i = j; j = t; }

        while (i < j) {
            Object temp = genes[i];
            genes[i] = genes[j];
            genes[j] = temp;
            i++;
            j--;
        }
        chromosome.setGenes(genes);
    }
}
