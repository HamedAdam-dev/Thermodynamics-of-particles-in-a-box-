"""pressure from wall collisions vs the ideal gas law."""
import argparse
import math
import pathlib
import matplotlib.pyplot as plt
import numpy as np
from gasbox.config import load_config
from gasbox.simulation import Simulation
from gasbox.theory import ideal_pressure

def run(cfg):
    """Call gasbox, return raw results."""
    sim = Simulation(cfg)
    T0 = sim.state.temperature()            # actual temperature of this random sample
    sim.run()
    return sim, T0

def analyse(sim, T0, cfg):
    """Turn results into numbers: mean pressure, error, theory, difference in sigmas."""
    P, dP = sim.pressure_meter.result()
    N_real = cfg.particles.n_sim * cfg.particles.weight
    V = math.prod(cfg.box.size)
    P_theory = ideal_pressure(N_real, V, T0) * (cfg.particles.n_sim - 1) / cfg.particles.n_sim
    return {"P": P, "dP": dP, "P_theory": P_theory, "sigmas": (P - P_theory) / dP}

def plot(sim, stats):
    readings = np.mean(sim.pressure_meter.readings, axis=1)
    windows = np.arange(1, len(readings) + 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(windows, readings, "o", label="measured, per window")
    ax.axhline(stats["P_theory"], color="k", label="NkT/V")
    ax.set_xlabel("time window")
    ax.set_ylabel("pressure (Pa)")
    ax.legend()
    return fig

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    cfg = load_config(parser.parse_args().config)

    sim, T0 = run(cfg)
    stats = analyse(sim, T0, cfg)
    print(f"P = {stats['P']:.1f} ± {stats['dP']:.1f} Pa, theory {stats['P_theory']:.1f} Pa "
          f"({stats['sigmas']:+.1f} sigma)")

    out = pathlib.Path("results/figures")
    out.mkdir(parents=True, exist_ok=True)
    plot(sim, stats).savefig(out / "pressure.png", dpi=150)

if __name__ == "__main__":
    main()