package ga_toolbox.core;

import ga_toolbox.interfaces.IChromosome;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;

public class Population {
    private List<IChromosome> chromosomes;

    public Population() {
        this.chromosomes = new ArrayList<>();
    }

    public Population(List<IChromosome> chromosomes) {
        this.chromosomes = chromosomes;
    }

    public void addChromosome(IChromosome chromosome) {
        chromosomes.add(chromosome);
    }

    public IChromosome getChromosome(int index) {
        return chromosomes.get(index);
    }

    public List<IChromosome> getChromosomes() {
        return chromosomes;
    }

    public int size() {
        return chromosomes.size();
    }


    public IChromosome getFittest() {
        IChromosome fittest = chromosomes.get(0);
        for (int i = 1; i < chromosomes.size(); i++) {
            if (chromosomes.get(i).getFitness() > fittest.getFitness()) {
                fittest = chromosomes.get(i);
            }
        }
        return fittest;
    }


    public void sortDescending() {
        Collections.sort(chromosomes, Comparator.comparingDouble(IChromosome::getFitness).reversed());
    }
}