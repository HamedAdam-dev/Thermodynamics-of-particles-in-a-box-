
import numpy as np

from gasbox.simulation import Simulation

def test_energy_conserved_with_collisions(collision_cfg):
    sim = Simulation(collision_cfg)
    e0 = sim.state.kinetic_energy()
    sim.run()
    assert sim.n_collisions > 0                           # otherwise the test proves nothing
    assert abs(sim.state.kinetic_energy() / e0 - 1) < 1e-12

def test_momentum_conserved_without_walls(collision_cfg):
    collision_cfg.box.walls = "periodic"
    sim = Simulation(collision_cfg)
    p0 = sim.state.momentum()
    scale = np.sum(sim.state.mass * sim.state.speeds())  # typical size of momentum
    sim.run()
    assert sim.n_collisions > 0
    assert np.all(np.abs(sim.state.momentum() - p0) < 1e-12 * scale)