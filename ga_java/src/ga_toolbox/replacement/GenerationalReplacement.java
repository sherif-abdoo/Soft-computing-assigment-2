package ga_toolbox.replacement;

import ga_toolbox.interfaces.IChromosome;
import java.util.List;

public class GenerationalReplacement implements IReplacement {

    @Override
    public List<IChromosome> replace(List<IChromosome> parents, List<IChromosome> offspring) {
        return offspring;
    }
}