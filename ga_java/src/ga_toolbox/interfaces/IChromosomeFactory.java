package ga_toolbox.interfaces;

/**
 * Creates the initial chromosomes. Lets each problem decide how a random
 * individual looks (e.g. a random permutation for routing problems).
 */
public interface IChromosomeFactory {
    IChromosome create();
}
