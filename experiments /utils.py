import argparse, pathlib
import numpy as np
import matplotlib.pyplot as plt 
from gasbox.config import load_config

DATA = pathlib.Path("results/data")
FIGS = pathlib.Path("results/figures")

def parse_args(defualt_config:str):
    """--config path, --seed override, --quick flag (small N for testing)."""
    pass

def setup(default_config:str):
    """Parse args, load config, apply overrides, make RNG. Returns (cfg, rng)."""
    pass
def save_data(name:str,**arrays)->None:
    """np.savez to results/data/<name>.npz, including the resolved config as text."""
    pass

def save_figure(fig:plt.Figure,name:str)->None:
    """Save as PDF (for the report) and PNG (for the README)."""
    pass

def mean_and_error(samples: np.ndarray) -> tuple[float, float]:
    """Mean and standard error (spread / sqrt(number of samples))."""
    pass
