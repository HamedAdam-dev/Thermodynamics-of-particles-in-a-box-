"""Neighbour search and hard-sphere collisions.

Divide the box into a grid of cells, each at least one collision diameter wide.
Two particles can only touch if they're in the same cell or in neighbouring cells,
so only those pairs are checked and the cost grows roughly as N.
"""
from itertools import combinations

import numpy as np

HALF_SHELL = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
              if (dx, dy, dz) > (0, 0, 0)]

class CellList:
    def __init__(self, box, cell_size):
        self.box = np.asarray(box, dtype=float)
        self.n_cells = np.maximum((self.box // cell_size).astype(int), 1)
        self.cell_size = self.box / self.n_cells

    def build(self, pos):
        """Sort particles into cells. Call once per step, after the walls."""
        index = np.floor(pos / self.cell_size).astype(int)
        index = np.clip(index, 0, self.n_cells - 1)
        self.cells = {}
        for p, c in enumerate(map(tuple, index)):
            self.cells.setdefault(c, []).append(p)

    def candidate_pairs(self):
        """Pairs in the same cell, plus pairs in neighbouring cells."""
        pairs = []
        for c, members in self.cells.items():
            pairs.extend(combinations(members, 2))                         # same cell
            for d in HALF_SHELL:
                other = self.cells.get((c[0] + d[0], c[1] + d[1], c[2] + d[2]))
                if other:
                    pairs.extend((i, j) for i in members for j in other)   # neighbour cell
        return np.array(pairs, dtype=int).reshape(-1, 2)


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