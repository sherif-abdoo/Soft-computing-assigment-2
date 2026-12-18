package ga_toolbox.crossover;

import ga_toolbox.interfaces.IChromosome;
import java.util.Arrays;
import java.util.Random;

public class MultipointCrossover implements ICrossover {
    private int numPoints;
    private Random random;

    public MultipointCrossover(int numPoints){
        this.numPoints=numPoints;
        this.random = new Random();
    }

    @Override
    public IChromosome[] crossover(IChromosome p1, IChromosome p2){
        Object[] genes1 = p1.getGenes();
        Object[] genes2 = p2.getGenes();
        int length= genes1.length;

        int[] points = new int[numPoints];
        for(int i=0; i<numPoints; i++){
            points[i] = random.nextInt(length-1)+1;
        }
        Arrays.sort(points);

        Object[] child1 = new Object[length];
        Object[] child2 = new Object[length];

        boolean swap = false;
        int prevPoint = 0;

        for (int point : points) {
            for (int i = prevPoint; i < point; i++) {
                child1[i] = swap ? genes2[i] : genes1[i];
                child2[i] = swap ? genes1[i] : genes2[i];
            }
            prevPoint = point;
            swap = !swap;
        }

        for (int i = prevPoint; i < length; i++) {
            child1[i] = swap ? genes2[i] : genes1[i];
            child2[i] = swap ? genes1[i] : genes2[i];
        }

        return new IChromosome[] {
                p1.createNew(child1),
                p2.createNew(child2)
        };
    }
}
