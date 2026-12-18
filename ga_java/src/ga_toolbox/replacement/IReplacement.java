package ga_toolbox.replacement;

import ga_toolbox.interfaces.IChromosome;
import java.util.List;

public interface IReplacement {

    List<IChromosome> replace(List<IChromosome> parents, List<IChromosome> offspring);
}