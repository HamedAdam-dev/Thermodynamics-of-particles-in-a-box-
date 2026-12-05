"""Shared setup and saving for the experiment scripts."""
import argparse
import pathlib
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import yaml

from gasbox.config import load_config
from gasbox.diagnostics import save

DATA = pathlib.Path("results/data")
FIGS = pathlib.Path("results/figures")


def parse_args(default_config: str) -> argparse.Namespace:
    """--config path, --seed override, --quick flag (a shorter run for testing)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=default_config, help="YAML config file")
    parser.add_argument("--seed", type=int, default=None, help="override run.seed")
    parser.add_argument("--quick", action="store_true", help="run 10%% of t_end, for testing")
    return parser.parse_args()


def setup(default_config: str):
    """Parse args, load config, apply overrides, make RNG. Returns (cfg, rng)."""
    args = parse_args(default_config)
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg.run.seed = args.seed
    if args.quick:
        cfg.run.t_end = 0.1 * float(cfg.run.t_end)
    rng = np.random.default_rng(int(cfg.run.seed))
    return cfg, rng


def config_text(cfg) -> str:
    """The resolved settings (W, diameters and all) as YAML text."""
    def to_dict(obj):
        if isinstance(obj, SimpleNamespace):
            return {k: to_dict(v) for k, v in vars(obj).items()}
        if isinstance(obj, (list, tuple)):
            return [to_dict(v) for v in obj]
        if isinstance(obj, np.generic):
            return obj.item()
        return obj
    return yaml.safe_dump(to_dict(cfg), sort_keys=False)


def save_data(name: str, cfg, **arrays) -> None:
    """np.savez to results/data/<name>.npz, including the resolved config as text."""
    save(DATA / f"{name}.npz", config_text(cfg), **arrays)


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save as PDF (for the report) and PNG (for the README)."""
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def mean_and_error(samples: np.ndarray) -> tuple[float, float]:
    """Mean and standard error (spread / sqrt(number of samples))."""
    samples = np.asarray(samples, dtype=float)
    if samples.size < 2:
        raise ValueError("need at least 2 samples for an error bar")
    return float(samples.mean()), float(samples.std(ddof=1) / np.sqrt(samples.size))