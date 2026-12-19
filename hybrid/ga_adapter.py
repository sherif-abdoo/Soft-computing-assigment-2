import subprocess
import numpy as np

JAVA_CLASSPATH = "ga_java/out"


def run_ga(fitness, n_genes, pop_size, generations, seed=42):
    proc = subprocess.Popen(
        ["java", "-cp", JAVA_CLASSPATH, "HybridMain",
         str(n_genes), str(pop_size), str(generations), str(seed)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    best, best_fit, history = None, None, []
    for line in proc.stdout:
        p = line.split()
        if not p:
            continue
        if p[0] == "EVAL":
            genes = np.array([float(x) for x in p[1:]])
            proc.stdin.write(f"{float(fitness(genes))}\n")
            proc.stdin.flush()
        elif p[0] == "HIST":
            history.append(float(p[1]))
        elif p[0] == "BEST":
            best_fit = float(p[1])
            best = np.array([float(x) for x in p[2:]])
    proc.wait()
    if best is None:
        raise RuntimeError("Java GA ended without a BEST line (exit code "
                           f"{proc.returncode}); see the error above.")
    return best, best_fit, history
