"""Ties everything together: one Simulation object runs one gas from start to finish."""
import numpy as np

from gasbox import walls
from gasbox.collisions import CellList, find_colliding, resolve
from gasbox.constants import K_B
from gasbox.diagnostics import PressureMeter
from gasbox.initialise import initialise


class Simulation:
    """This class ties everything together."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = np.random.default_rng(int(cfg.run.seed))
        self.state = initialise(cfg, self.rng)
        self.dt = float(cfg.integrator.dt)
        self.t = 0.0
        self.steps = 0
        self.n_collisions = 0
        self.pressure_meter = PressureMeter(cfg.box.size, cfg.diagnostics.pressure_window)
        self.pressure = None

        self.collisions_on = bool(cfg.particles.collisions)
        if self.collisions_on and cfg.integrator.neighbour_search == "cell_list":
            v_close = 8 * np.sqrt(K_B * cfg.gas.temperature / self.state.mass.min())
            cell_size = 2 * self.state.radius.max() + v_close * self.dt
            self.cells = CellList(cfg.box.size, cell_size)
        else:
            self.cells = None

    def step(self):
        """Advance the gas by one time step: move, bounce off walls, measure, collide."""
        s, cfg = self.state, self.cfg

        s.position += s.velocity * self.dt

        if cfg.box.walls == "specular":
            impulse = walls.specular(s, cfg.box.size, cfg.particles.weight)
        elif cfg.box.walls == "periodic":
            impulse = walls.periodic(s, cfg.box.size)
        else:
            raise ValueError(f"unknown wall model '{cfg.box.walls}'")

        self.pressure_meter.add(impulse, self.dt)
        self.pressure = self.pressure_meter.latest

        if self.collisions_on:
            if self.cells is not None:
                self.cells.build(s.position)
                pairs = self.cells.candidate_pairs()
            else:
                pairs = np.column_stack(np.triu_indices(s.n, k=1))
            hits = find_colliding(s.position, s.velocity, s.radius, pairs)
            self.n_collisions += resolve(s, hits)

        self.t += self.dt
        self.steps += 1

    def run(self, t_end=None, sample_every=None):
        """Step until t_end. Returns time series of energy, momentum and collisions."""
        t_end = float(self.cfg.run.t_end if t_end is None else t_end)
        sample_every = int(sample_every or self.cfg.diagnostics.sample_every)
        n_steps = int(round(t_end / self.dt))

        times, energy, momentum, collisions = [], [], [], []

        for i in range(n_steps):
            if i % sample_every == 0:
                times.append(self.t)
                energy.append(self.state.kinetic_energy())
                momentum.append(np.linalg.norm(self.state.momentum()))
                collisions.append(self.n_collisions)
            self.step()

        return {
            "t": np.array(times),
            "kinetic_energy": np.array(energy),
            "momentum": np.array(momentum),
            "collisions": np.array(collisions),
            "pressures": np.mean(self.pressure_meter.readings, axis=1)
                         if self.pressure_meter.readings else np.array([]),
        }