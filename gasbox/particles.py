from dataclasses import dataclass
import numpy as np
from gasbox.constants import K_B

@dataclass
class ParticleState:
    position: np.ndarray   # (N, 3), m
    velocity: np.ndarray   # (N, 3), m/s
    mass: np.ndarray       # (N,), kg
    radius: np.ndarray     # (N,), m
    species: np.ndarray    # (N,), e.g. "N2"

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=float)
        self.velocity = np.asarray(self.velocity, dtype=float)
        self.mass = np.asarray(self.mass, dtype=float)
        self.radius = np.asarray(self.radius, dtype=float)
        self.species = np.asarray(self.species)

        n = len(self.position)
        if self.position.shape != (n, 3) or self.velocity.shape != (n, 3):
            raise ValueError("position and velocity must both have shape (N, 3)")
        for name in ("mass", "radius", "species"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} must have shape (N,) with N = {n}")

    @property
    def n(self):
        """Number of particles."""
        return len(self.position)

    def kinetic_energy(self):
        return 0.5 * np.sum(self.mass * np.sum(self.velocity**2, axis=1))

    def momentum(self):
        return np.sum(self.mass[:, np.newaxis] * self.velocity, axis=0)

    def speeds(self):
        return np.linalg.norm(self.velocity, axis=1)
    
    def temperature(self):
        if self.n < 2:
            raise ValueError("temperature needs at least 2 particles")
        return 2 * self.kinetic_energy() / (3 * (self.n - 1) * K_B)

    def copy(self):
        """Independent copy, so snapshots are not changed by later steps."""
        return ParticleState(self.position.copy(),
                             self.velocity.copy(),
                             self.mass.copy(),
                             self.radius.copy(),
                             self.species.copy())
    