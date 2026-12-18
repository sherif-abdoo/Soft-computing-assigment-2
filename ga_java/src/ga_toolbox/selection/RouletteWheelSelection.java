package ga_toolbox.selection;

import ga_toolbox.interfaces.IChromosome;
import java.util.List;
import java.util.Random;

public class RouletteWheelSelection implements ISelection{
    private Random random;

    public RouletteWheelSelection(){
        this.random = new Random();
    }

    @Override
    public IChromosome select(List<IChromosome> population) {
        double totalFitness = 0.0;
        for (IChromosome chrom : population) {
            totalFitness += Math.max(0, chrom.getFitness());
        }

        if (totalFitness == 0.0) {
            return population.get(random.nextInt(population.size()));
        }

        double randomValue = random.nextDouble() * totalFitness;
        double currentSum = 0.0;

        for (IChromosome chrom : population) {
            currentSum += Math.max(0, chrom.getFitness());
            if (currentSum >= randomValue) {
                return chrom;
            }
        }

        return population.get(population.size() - 1);
    }
}
