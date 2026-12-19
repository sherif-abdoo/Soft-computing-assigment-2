package ga_toolbox.replacement;

import ga_toolbox.interfaces.IChromosome;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

public class ElitistReplacement implements IReplacement {
    private int elitismCount;

    public ElitistReplacement(int elitismCount) {
        this.elitismCount = elitismCount;
    }

    @Override
    public List<IChromosome> replace(List<IChromosome> parents, List<IChromosome> offspring) {
        List<IChromosome> nextGeneration = new ArrayList<>();

        List<IChromosome> sortedParents = new ArrayList<>(parents);
        sortedParents.sort(Comparator.comparingDouble(IChromosome::getFitness).reversed());

        for (int i = 0; i < elitismCount && i < sortedParents.size(); i++) {
            nextGeneration.add(sortedParents.get(i).copy());
        }

        int remainingSlots = parents.size() - elitismCount;
        for (int i = 0; i < remainingSlots && i < offspring.size(); i++) {
            nextGeneration.add(offspring.get(i));
        }

        return nextGeneration;
    }
}
