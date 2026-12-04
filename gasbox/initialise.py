import numpy as np
from gasbox.particles import ParticleState
from gasbox.constants import K_B, get_species

def place_positions(n, box, radius, rng, max_attempts=1000):
    """Random non-overlapping positions for n spheres inside the box."""
    box = np.asarray(box, dtype=float)
    radius = np.broadcast_to(np.asarray(radius, dtype=float), (n,))
    position = np.empty((n, 3))

    for i in range(n):
        r = radius[i]
        if np.any(2 * r >= box):

            raise ValueError(f"Particle diameter {2*r:.3g} m does not fit in the box")
        for _ in range(max_attempts):
            trial = rng.uniform(r, box - r)
            dist = np.linalg.norm(position[:i] - trial, axis=1)
            if np.all(dist >= radius[:i] + r):
                position[i] = trial
                break
        else:
            raise RuntimeError(f"Could not place particle {i}: box too full")

    return position

def maxwell_boltzmann_velocities(n, mass, T, rng):
    """Draw n velocities from the Maxwell-Boltzmann distribution at temperature T.
    rng : NumPy random generator
    Returns an array of shape (n, 3), m/s.

    """
    sigma = np.sqrt(K_B * T / np.asarray(mass, dtype=float))
    return rng.normal(0.0, 1.0, size=(n, 3)) * np.reshape(sigma, (-1, 1))

def monoenergetic_velocities(n, speed, rng):
    """n velocities with the same speed and uniformly random directions.

    Returns an array (n, 3), m/s.
    """
    g = rng.normal(size=(n, 3))
    directions = g / np.linalg.norm(g, axis=1, keepdims=True)
    return speed * directions

def remove_drift(velocity, mass):
    """Subtract the centre-of-mass velocity so the total momentum is zero."""
    mass = np.broadcast_to(np.asarray(mass, dtype=float), (len(velocity),))
    v_cm = np.sum(mass[:, None] * velocity, axis=0) / np.sum(mass)
    return velocity - v_cm

def initialise(cfg, rng):
    """Build the starting ParticleState from the config."""
    n = cfg.particles.n_sim
    properties = get_species(cfg.gas.species)
    mass = np.full(n, properties["mass"])
    d = cfg.particles.collision_diameter if cfg.particles.collisions else 0.0   # points if no collisions
    radius = np.full(n, 0.5 * d)
    species = np.full(n, cfg.gas.species)
    position = place_positions(n, cfg.box.size, radius, rng)

    if cfg.gas.velocity_init == "monoenergetic":
        v_0 = np.sqrt(3 * K_B * cfg.gas.temperature / properties["mass"])
        velocity = monoenergetic_velocities(n, v_0, rng)
    else:
        velocity = maxwell_boltzmann_velocities(n, mass, cfg.gas.temperature, rng)
        velocity = remove_drift(velocity, mass)

    return ParticleState(position, velocity, mass, radius, species)