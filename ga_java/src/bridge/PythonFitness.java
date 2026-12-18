package bridge;

import ga_toolbox.interfaces.IChromosome;
import ga_toolbox.interfaces.IFitnessFunction;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

/**
 * Fitness function that lives in Python. For every chromosome it sends
 * "EVAL g1 g2 ... gn" on stdout and reads the fitness (one line) from stdin.
 * Results are cached, because training a network is expensive and the GA
 * often re-evaluates identical chromosomes (copies of parents).
 */
public class PythonFitness implements IFitnessFunction {
    private final BufferedReader in =
            new BufferedReader(new InputStreamReader(System.in));
    private final Map<String, Double> cache = new HashMap<>();

    @Override
    public double evaluate(IChromosome chromosome) {
        Object[] genes = chromosome.getGenes();
        String key = Arrays.toString(genes);
        Double cached = cache.get(key);
        if (cached != null) return cached;

        StringBuilder sb = new StringBuilder("EVAL");
        for (Object g : genes) sb.append(' ').append(((Number) g).doubleValue());
        System.out.println(sb);
        System.out.flush();

        try {
            String line = in.readLine();
            if (line == null) throw new IllegalStateException("Python closed the connection");
            double fitness = Double.parseDouble(line.trim());
            cache.put(key, fitness);
            return fitness;
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
    }
}
