"""run time per step against N, all-pairs vs cell list."""
import argparse
import pathlib
import time
import matplotlib.pyplot as plt
import numpy as np

from gasbox.config import load_config
from gasbox.simulation import Simulation

N_VALUES = {"all_pairs": [250, 500, 1000, 2000, 4000],
            "cell_list": [250, 500, 1000, 2000, 4000, 8000, 16000]}
STEPS = 20                      # steps timed per point

def make_config(path, n, method, ref):
    """Same gas density for every N: the box grows with N, W and the diameter stay fixed."""
    cfg = load_config(path)
    side = ref.box.size[0] * (n / ref.particles.n_sim) ** (1 / 3)
    cfg.box.size = [side, side, side]
    cfg.particles.n_sim = n
    cfg.particles.weight = ref.particles.weight
    cfg.particles.collision_diameter = ref.particles.collision_diameter
    cfg.integrator.neighbour_search = method
    return cfg

def run(path):
    """Time STEPS steps for each N and each method. Returns {method: (N array, seconds per step)}."""
    ref = load_config(path)
    results = {}
    for method, n_values in N_VALUES.items():
        times = []
        for n in n_values:
            sim = Simulation(make_config(path, n, method, ref))
            sim.step()                                  # warm-up, not timed
            start = time.perf_counter()
            for _ in range(STEPS):
                sim.step()
            times.append((time.perf_counter() - start) / STEPS)
            print(f"{method:9s} N = {n:6d}: {times[-1] * 1e3:8.2f} ms per step")
        results[method] = (np.array(n_values), np.array(times))
    return results

def analyse(results):
    """Slope of log(time) against log(N): about 2 for all-pairs, about 1 for the cell list."""
    return {method: np.polyfit(np.log(n), np.log(t), 1)[0] for method, (n, t) in results.items()}

def plot(results, slopes):
    fig, ax = plt.subplots(figsize=(6, 4))
    for method, (n, t) in results.items():
        ax.loglog(n, t * 1e3, "o-", label=f"{method.replace('_', ' ')} (slope {slopes[method]:.2f})")
    ax.set_xlabel("number of particles N")
    ax.set_ylabel("time per step (ms)")
    ax.legend()
    return fig

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rarefied.yaml")
    path = parser.parse_args().config

    results = run(path)
    slopes = analyse(results)
    for method, slope in slopes.items():
        print(f"{method}: time grows as N^{slope:.2f}")

    out = pathlib.Path("results/figures")
    out.mkdir(parents=True, exist_ok=True)
    plot(results, slopes).savefig(out / "scaling_vs_N.png", dpi=150)

if __name__ == "__main__":
    main()