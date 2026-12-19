package ga_toolbox.core;

import ga_toolbox.crossover.ICrossover;
import ga_toolbox.crossover.MultipointCrossover;
import ga_toolbox.interfaces.IChromosome;
import ga_toolbox.interfaces.IChromosomeFactory;
import ga_toolbox.interfaces.IFeasibilityCheck;
import ga_toolbox.interfaces.IFitnessFunction;
import ga_toolbox.mutation.IMutation;
import ga_toolbox.replacement.ElitistReplacement;
import ga_toolbox.replacement.IReplacement;
import ga_toolbox.selection.ISelection;
import ga_toolbox.selection.TournamentSelection;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Problem-independent GA engine. The problem supplies a chromosome factory,
 * a fitness function (higher = better) and optionally a feasibility check.
 * Every operator can be swapped through the setters.
 *
 * Infeasible solutions are handled by a penalty: their fitness is multiplied
 * by config.infeasiblePenaltyFactor. The engine also remembers the best
 * FEASIBLE chromosome ever seen, which is what the user should read at the end.
 */
public class GeneticAlgorithm {
    private final GAConfig config;
    private final IChromosomeFactory factory;
    private final IFitnessFunction fitnessFunction;

    private IFeasibilityCheck feasibilityCheck = c -> true;
    private ISelection selection = new TournamentSelection(3);
    private ICrossover crossover = new MultipointCrossover(2);
    private IMutation mutation;
    private IReplacement replacement;

    private final Random random = new Random();

    private IChromosome bestFeasible;
    private IChromosome bestOverall;
    private final List<Double> history = new ArrayList<>();

    public GeneticAlgorithm(GAConfig config, IChromosomeFactory factory, IFitnessFunction fitnessFunction) {
        this.config = config;
        this.factory = factory;
        this.fitnessFunction = fitnessFunction;
        this.replacement = new ElitistReplacement(config.getElitismCount());
    }

    public GeneticAlgorithm setFeasibilityCheck(IFeasibilityCheck f) { this.feasibilityCheck = f; return this; }
    public GeneticAlgorithm setSelection(ISelection s) { this.selection = s; return this; }
    public GeneticAlgorithm setCrossover(ICrossover c) { this.crossover = c; return this; }
    public GeneticAlgorithm setMutation(IMutation m) { this.mutation = m; return this; }
    public GeneticAlgorithm setReplacement(IReplacement r) { this.replacement = r; return this; }

    public IChromosome getBestFeasible() { return bestFeasible; }
    public IChromosome getBestOverall() { return bestOverall; }
    /** Best fitness of every generation (index 0 = initial population). */
    public List<Double> getHistory() { return history; }

    public IChromosome run() {
        if (mutation == null) {
            throw new IllegalStateException("A mutation operator must be set before run().");
        }
        bestFeasible = null;
        bestOverall = null;
        history.clear();

        Population population = new Population();
        for (int i = 0; i < config.getPopSize(); i++) {
            IChromosome c = factory.create();
            evaluate(c);
            population.addChromosome(c);
        }
        history.add(population.getFittest().getFitness());

        for (int gen = 0; gen < config.getGens(); gen++) {
            List<IChromosome> parents = population.getChromosomes();
            List<IChromosome> offspring = new ArrayList<>();

            while (offspring.size() < config.getPopSize()) {
                IChromosome p1 = selection.select(parents);
                IChromosome p2 = selection.select(parents);

                IChromosome[] children;
                if (random.nextDouble() < config.getCrossoverRate()) {
                    children = crossover.crossover(p1, p2);
                } else {
                    children = new IChromosome[]{p1.copy(), p2.copy()};
                }

                for (IChromosome child : children) {
                    mutation.mutate(child);
                    evaluate(child);
                    if (offspring.size() < config.getPopSize()) offspring.add(child);
                }
            }

            population = new Population(new ArrayList<>(replacement.replace(parents, offspring)));
            history.add(population.getFittest().getFitness());
        }
        return bestFeasible != null ? bestFeasible : bestOverall;
    }

    private void evaluate(IChromosome c) {
        double fitness = fitnessFunction.evaluate(c);
        boolean feasible = feasibilityCheck.isFeasible(c);
        if (!feasible) fitness *= config.getInfeasiblePenaltyFactor();
        c.setFitness(fitness);

        if (bestOverall == null || fitness > bestOverall.getFitness()) bestOverall = c.copy();
        if (feasible && (bestFeasible == null || fitness > bestFeasible.getFitness())) bestFeasible = c.copy();
    }
}
