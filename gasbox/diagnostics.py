"""Measurements taken while the simulation runs, and saving results to disk."""
import pathlib

import numpy as np

class PressureMeter:
    """Pressure from momentum delivered to the 6 walls, averaged over fixed time windows."""

    def __init__(self, box, window):
        Lx, Ly, Lz = box
        # wall order matches walls.py: x-, x+, y-, y+, z-, z+
        self.area = np.array([Ly * Lz, Ly * Lz, Lx * Lz, Lx * Lz, Lx * Ly, Lx * Ly])
        self.window = window
        self.readings = []                 # one array of 6 wall pressures per finished window
        self._impulse = np.zeros(6)
        self._elapsed = 0.0

    def add(self, impulse, dt):
        """Call every step with the momentum walls.py returned and the step length."""
        self._impulse += impulse
        self._elapsed += dt
        if self._elapsed >= self.window * (1 - 1e-9):        # window finished
            self.readings.append(self._impulse / (self.area * self._elapsed))
            self._impulse[:] = 0.0
            self._elapsed = 0.0

    @property
    def latest(self):
        """Pressure from the most recent finished window (average of the 6 walls), or None."""
        return float(np.mean(self.readings[-1])) if self.readings else None

    def result(self):
        """Mean pressure and its standard error over all finished windows."""
        per_window = np.mean(self.readings, axis=1)            # average the 6 walls
        k = len(per_window)
        if k < 2:
            raise ValueError("need at least 2 finished windows for an error bar")
        return float(per_window.mean()), float(per_window.std(ddof=1) / np.sqrt(k))


def speed_histogram(speeds, bins=40, v_max=None):
    """Counts of particles per speed bin. Returns (counts, edges, centres)."""
    speeds = np.asarray(speeds, dtype=float)
    if v_max is None:
        v_max = 1.05 * speeds.max()
    counts, edges = np.histogram(speeds, bins=bins, range=(0.0, v_max))
    centres = 0.5 * (edges[:-1] + edges[1:])
    return counts, edges, centres

def save(path, config_text, **arrays):
    """Save arrays to a compressed .npz file, with the config text that produced them."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, config=np.array(config_text), **arrays)