"""Load the settings for one run from a YAML file."""
import math
import pathlib
from types import SimpleNamespace
import yaml
from gasbox.constants import K_B, get_species


def _read(path):
    """Read a YAML file; if it has 'base:', load that first and overwrite it section by section."""
    path = pathlib.Path(path)
    data = yaml.safe_load(path.read_text())
    base = data.pop("base", None)
    if base:
        merged = _read(path.parent / base)
        for section, values in data.items():
            merged.setdefault(section, {}).update(values)
        data = merged
    return data


def _ns(d):
    """Dicts -> objects, so you can write cfg.gas.temperature. Number-like text -> float."""
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in d.items()})
    if isinstance(d, str):
        try:
            return float(d)       # PyYAML reads 1e5 as text
        except ValueError:
            return d
    return d

def load_config(path):
    cfg = _ns(_read(path))
    g, p, b = cfg.gas, cfg.particles, cfg.box
    props = get_species(g.species)
    p.n_sim = int(p.n_sim)

    # P = n k_B T: fill in whichever is missing
    if g.pressure is not None:
        g.number_density = g.pressure / (K_B * g.temperature)
    else:
        g.pressure = g.number_density * K_B * g.temperature

    # statistical weight and collision diameter
    if p.weight == "auto":
        p.weight = g.number_density * math.prod(b.size) / p.n_sim
    if p.collision_diameter == "auto":
        p.collision_diameter = props["diameter"] * math.sqrt(p.weight)

    if p.collisions and p.collision_diameter > min(b.size) / 10:
        raise ValueError(f"collision diameter {p.collision_diameter:.3g} m is too big for the box")
    return cfg