package ga_toolbox.selection;

import ga_toolbox.interfaces.IChromosome;
import java.util.List;
import java.util.Random;

public class TournamentSelection implements ISelection {
    private int tournamentSize;
    private Random random;


    public TournamentSelection(int tournamentSize) {
        if (tournamentSize < 2) {
            throw new IllegalArgumentException("Tournament size must be at least 2.");
        }
        this.tournamentSize = tournamentSize;
        this.random = new Random();
    }

    @Override
    public IChromosome select(List<IChromosome> population) {
        IChromosome best = null;

        for (int i = 0; i < tournamentSize; i++) {
            int randomIndex = random.nextInt(population.size());
            IChromosome randomChrom = population.get(randomIndex);

            if (best == null || randomChrom.getFitness() > best.getFitness()) {
                best = randomChrom;
            }
        }

        return best;
    }
}