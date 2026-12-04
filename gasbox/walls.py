import numpy as np

def specular(state, box, weight=1.0):
    """Mirror particles back inside; reverse normal velocity. Returns momentum to each wall, shape (6,)."""
    box = np.asarray(box, dtype=float)
    impulse = np.zeros(6)
    radius, mass = state.radius, state.mass

    for k in range(3):
        low = state.position[:, k] < radius
        high = state.position[:, k] > box[k] - radius
        impulse[2*k] = weight * 2 * np.sum(mass[low] * np.abs(state.velocity[low, k]))
        impulse[2*k + 1] = weight * 2 * np.sum(mass[high] * np.abs(state.velocity[high, k]))
        state.position[low, k] = 2 * radius[low] - state.position[low, k]
        state.position[high, k] = 2 * (box[k] - radius[high]) - state.position[high, k]
        state.velocity[low, k] = np.abs(state.velocity[low, k])
        state.velocity[high, k] = -np.abs(state.velocity[high, k])

    return impulse

def diffuse(state, box, T_w, rng, weight=1.0):
    """Thermal walls at temperature T_w. Returns momentum to each wall, shape (6,)."""
    raise NotImplementedError("diffuse walls not written yet")

def periodic(state, box):
    """No walls, so no momentum transfer."""
    state.position %= np.asarray(box, dtype=float)
    return np.zeros(6)