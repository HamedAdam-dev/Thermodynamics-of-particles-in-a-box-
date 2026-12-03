"""gasbox: hard-sphere gas simulation for kinetic theory (PHYS389 Project 1)."""

__version__ = "0.1.0"

from gasbox.particles import ParticleState
from gasbox.simulation import Simulation
from gasbox.config import load_config

__all__ = ["ParticleState", "Simulation", "load_config"]