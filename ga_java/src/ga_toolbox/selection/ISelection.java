package ga_toolbox.selection;

import ga_toolbox.interfaces.IChromosome;
import java.util.List;

public interface ISelection {
    IChromosome select (List<IChromosome> population);
}
