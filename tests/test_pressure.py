import math

from gasbox.simulation import Simulation
from gasbox.theory import ideal_pressure


def test_pressure_matches_ideal_gas(small_cfg):
    sim = Simulation(small_cfg)
    T0 = sim.state.temperature()                          # this sample's actual temperature
    sim.run()
    P, dP = sim.pressure_meter.result()
    n = small_cfg.particles.n_sim
    N_real = n * small_cfg.particles.weight
    P_theory = ideal_pressure(N_real, math.prod(small_cfg.box.size), T0) * (n - 1) / n
    assert abs(P - P_theory) < 3 * dP