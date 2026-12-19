package ga_toolbox.core;

/**
 * Hyper-parameters of the GA. Every field has a sensible default,
 * so the user only sets what they want to change.
 */
public class GAConfig {
    private int popSize = 100;
    private int gens = 500;
    private double crossoverRate = 0.8;
    private double mutationRate = 0.1;
    private int elitismCount = 2;
    // Fitness of an infeasible chromosome is multiplied by this factor (0 < f <= 1).
    private double infeasiblePenaltyFactor = 0.1;

    public int getPopSize() {return popSize;}
    public void setPopSize(int popSize) {this.popSize = popSize;}

    public int getGens() {return gens;}
    public void setGens(int gens) {this.gens = gens;}

    public double getCrossoverRate() {return crossoverRate;}
    public void setCrossoverRate(double crossoverRate) {this.crossoverRate = crossoverRate;}

    public double getMutationRate() {return mutationRate;}
    public void setMutationRate(double mutationRate) {this.mutationRate = mutationRate;}

    public int getElitismCount() {return elitismCount;}
    public void setElitismCount(int elitismCount) {this.elitismCount = elitismCount;}

    public double getInfeasiblePenaltyFactor() {return infeasiblePenaltyFactor;}
    public void setInfeasiblePenaltyFactor(double f) {this.infeasiblePenaltyFactor = f;}
}
