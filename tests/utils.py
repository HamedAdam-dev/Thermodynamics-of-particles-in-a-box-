import numpy as np 

from gasbox.constants import get_species
from gasbox.particles import ParticleState

N2_Mass = get_species("N2")["mass"]

def make_state(position, velocity, radius =0.0, mass =N2_Mass):
    """A ParticleState from plain lists, for hand-built test cases"""

    position = np.atleast_2d(np.asarray(position,dtype=float))
    velocity = np.atleast_2d(np.asarray(velocity, dtype=float))
    n = len(position)

    return ParticleState(position, velocity, np.full(n,mass,dtype=float),  
                        np.full(n, radius, dtype=float), np.full(n,"N2"))