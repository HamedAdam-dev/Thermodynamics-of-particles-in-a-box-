"""Physical constants and gas species data for gasbox.

Constants come from scipy.constants (CODATA values).

"""
from scipy import constants as _c

# --- Fundamental constants (SI units) ---
K_B = _c.k                 # Boltzmann constant, J/K
N_A = _c.N_A               # Avogadro constant, 1/mol
AMU = _c.atomic_mass       # atomic mass constant (1/12 of a carbon-12 atom), kg

# --- Reference conditions ---
T_STP = 273.15             # K
P_STP = 1.0e5              # Pa (IUPAC STP; gives n = 2.65e25 m^-3 as in the guide)


SPECIES = {
    "He": {"mass": 4.002602 * AMU, "diameter": 0.260e-9},
    "N2": {"mass": 28.0134 * AMU,  "diameter": 0.364e-9},
    "O2": {"mass": 31.9988 * AMU,  "diameter": 0.346e-9},
    "Ar": {"mass": 39.948 * AMU,   "diameter": 0.340e-9},
}


def get_species(name: str) -> dict:
    """Look up a species, with a clear error for typos in config files."""
    try:
        return SPECIES[name]
    except KeyError:
        raise ValueError(f"Unknown species '{name}'. Known: {sorted(SPECIES)}") from None