package ga_toolbox.crossover;

import ga_toolbox.interfaces.IChromosome;
import java.util.Random;

public class OrderCrossover implements ICrossover {
    private Random random;

    public OrderCrossover() {
        this.random = new Random();
    }

    @Override
    public IChromosome[] crossover(IChromosome p1, IChromosome p2) {
        Object[] genes1 = p1.getGenes();
        Object[] genes2 = p2.getGenes();
        int length = genes1.length;

        int start = random.nextInt(length);
        int end = random.nextInt(length);
        if (start > end) {
            int temp = start; start = end; end = temp;
        }

        Object[] child1 = new Object[length];
        Object[] child2 = new Object[length];

        for (int i = start; i <= end; i++) {
            child1[i] = genes1[i];
            child2[i] = genes2[i];
        }

        int idx = (end + 1) % length;
        for (int i = 0; i < length; i++) {
            int p2Idx = (end + 1 + i) % length;
            if (!contains(child1, genes2[p2Idx])) {
                child1[idx] = genes2[p2Idx];
                idx = (idx + 1) % length;
            }
        }

        idx = (end + 1) % length;
        for (int i = 0; i < length; i++) {
            int p1Idx = (end + 1 + i) % length;
            if (!contains(child2, genes1[p1Idx])) {
                child2[idx] = genes1[p1Idx];
                idx = (idx + 1) % length;
            }
        }

        return new IChromosome[] {
                p1.createNew(child1),
                p2.createNew(child2)
        };
    }

    private boolean contains(Object[] arr, Object val) {
        for (Object o : arr) {
            if (o != null && o.equals(val)) return true;
        }
        return false;
    }
}