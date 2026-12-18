import bridge.PythonFitness;
import ga_toolbox.core.GAConfig;
import ga_toolbox.core.GeneticAlgorithm;
import ga_toolbox.interfaces.IChromosome;
import ga_toolbox.mutation.UniformFloatMutation;
import ga_toolbox.representation.FloatChromosome;
import ga_toolbox.crossover.MultipointCrossover;
import ga_toolbox.selection.TournamentSelection;
import ga_toolbox.replacement.ElitistReplacement;

import java.util.List;

/**
 * Entry point used by Python: java HybridMain <nGenes> <popSize> <generations> <seed>
 * stdout is the channel to Python (EVAL / HIST / BEST lines only);
 * anything else must go to System.err.
 */
public class HybridMain {
    public static void main(String[] args) {
        int nGenes = Integer.parseInt(args[0]);
        int popSize = Integer.parseInt(args[1]);
        int generations = Integer.parseInt(args[2]);
        // args[3] = seed (the toolbox uses unseeded java.util.Random, see notes)

        GAConfig config = new GAConfig();
        config.setPopSize(popSize);
        config.setGens(generations);
        config.setCrossoverRate(0.8);
        config.setElitismCount(2);

        GeneticAlgorithm ga = new GeneticAlgorithm(
                config,
                () -> new FloatChromosome(nGenes, 0.0, 1.0),
                new PythonFitness())
                .setSelection(new TournamentSelection(3))
                .setCrossover(new MultipointCrossover(2))
                .setMutation(new UniformFloatMutation(0.2, 0.0, 1.0))
                .setReplacement(new ElitistReplacement(config.getElitismCount()));

        IChromosome best = ga.run();

        List<Double> history = ga.getHistory();
        for (double h : history) System.out.println("HIST " + h);

        StringBuilder sb = new StringBuilder("BEST " + best.getFitness());
        for (Object g : best.getGenes()) sb.append(' ').append(((Number) g).doubleValue());
        System.out.println(sb);
        System.out.flush();
    }
}
