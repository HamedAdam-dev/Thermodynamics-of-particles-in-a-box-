import numpy as np

def find_colliding(pos, vel, radius, pairs):
    """Return the subset of candidate pairs that are touching and approaching.

    pairs : array (P, 2) of particle index pairs (i, j) from the neighbour search
    """
    i, j = pairs[:, 0], pairs[:, 1]
    r_ij = pos[i] - pos[j]
    v_ij = vel[i] - vel[j]
    
    touching = np.sum(r_ij**2, axis=1) < (radius[i] + radius[j])**2
    approaching = np.sum(v_ij * r_ij, axis=1) < 0
    return pairs[touching & approaching]

def resolve(state, pairs):
    """Elastic hard-sphere collisions: update the velocities of each colliding pair."""
    for i, j in pairs:
        n = state.position[i] - state.position[j]
        n /= np.linalg.norm(n)
        mi, mj = state.mass[i], state.mass[j]
        dv = np.dot(state.velocity[i] - state.velocity[j], n)
        state.velocity[i] -= 2 * mj / (mi + mj) * dv * n
        state.velocity[j] += 2 * mi / (mi + mj) * dv * n

    return len(pairs)