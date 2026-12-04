"""Main window. Run with: python gui/app.py

The window does no physics of its own. It loads configs/default.yaml, calls
Simulation.step, and reads state.position and state.speeds. A slider release
changes temperature, particle number, or wall type on that config and makes
a new Simulation. The Maxwell–Boltzmann curve is whatever gasbox.theory returns.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from controls import Controls
from plots import PlotPanel
from view3d import ParticleView

CONFIG_PATH = ROOT / "configs" / "default.yaml"
STEPS_PER_FRAME = 5
FRAME_MS = 16  # about 60 frames per second


def field(obj, name):
    if isinstance(obj, dict):
        return obj[name]
    return getattr(obj, name)


def set_field(obj, name, value):
    if isinstance(obj, dict):
        obj[name] = value
    else:
        setattr(obj, name, value)


def load_repo_config():
    """The config that already lives in configs/default.yaml."""
    from gasbox.config import load_config

    cfg = load_config(str(CONFIG_PATH))
    if cfg is None:
        raise RuntimeError(f"load_config returned nothing for {CONFIG_PATH.name}")
    return cfg


def apply_sliders(cfg, temperature, n, walls):
    """Keep every other setting from the loaded file."""
    set_field(field(cfg, "gas"), "temperature", float(temperature))
    set_field(field(cfg, "particles"), "n_sim", int(n))
    set_field(field(cfg, "box"), "walls", walls)
    return cfg


def new_simulation(cfg):
    from gasbox.simulation import Simulation

    return Simulation(cfg)


_theory = None


def theory_curve(cfg, vmax):
    """(speed, density) from gasbox.theory.mb_speedpdf, or None.

    This does not evaluate the distribution. It only forwards the slider
    temperature and the species mass to gasbox and plots what comes back.
    """
    global _theory
    if _theory is None:
        try:
            from gasbox.constants import get_species
            from gasbox.theory import mb_speedpdf
            _theory = (mb_speedpdf, get_species)
        except Exception:
            _theory = False
    if _theory is False or vmax <= 0.0:
        return None
    mb_speedpdf, get_species = _theory
    grid = np.linspace(0.0, vmax, 200)
    try:
        gas = field(cfg, "gas")
        density = mb_speedpdf(grid, field(gas, "temperature"), get_species(field(gas, "species"))["mass"])
    except Exception:
        return None
    if density is None:
        return None
    density = np.asarray(density, dtype=float)
    if density.shape != grid.shape:
        return None
    return grid, density


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Particles in a box")
        self.view = ParticleView()
        self.plots = PlotPanel()
        self.controls = Controls(*_slider_start())
        self.sim = None
        self.cfg = None
        self.running = False
        self.steps = 0

        self.controls.settings_changed.connect(self.rebuild)
        self.controls.start_clicked.connect(self.start)
        self.controls.pause_clicked.connect(self.pause)
        self.controls.reset_clicked.connect(self.reset)

        body = QtWidgets.QWidget()
        columns = QtWidgets.QHBoxLayout()
        columns.addWidget(self.view, stretch=3)
        columns.addWidget(self.plots, stretch=2)
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(6, 6, 6, 0)
        layout.addLayout(columns, stretch=1)
        layout.addWidget(self.controls)
        self.setCentralWidget(body)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(FRAME_MS)
        self.rebuild()

    def rebuild(self):
        temperature, n, walls = self.controls.values()
        try:
            cfg = apply_sliders(load_repo_config(), temperature, n, walls)
            self.sim = new_simulation(cfg)
        except Exception as exc:
            self.sim = None
            self.controls.set_status(f"simulation unavailable: {exc}")
            return
        self.cfg = cfg
        self.steps = 0
        self.plots.clear_pressure()
        self.redraw()
        if not self.running:
            self.controls.set_status("paused")

    def start(self):
        if self.sim is None:
            self.rebuild()
        if self.sim is None:
            return
        self.running = True

    def pause(self):
        self.running = False
        self.controls.set_status("paused")

    def reset(self):
        self.running = False
        self.rebuild()

    def tick(self):
        if not self.running or self.sim is None:
            return
        try:
            for _ in range(STEPS_PER_FRAME):
                self.sim.step()
            self.steps += STEPS_PER_FRAME
            self.redraw()
        except Exception as exc:
            self.running = False
            self.controls.set_status(f"step failed: {exc}")

    def redraw(self):
        state = self.sim.state
        speeds = state.speeds()
        self.view.update_particles(state.position, speeds, field(field(self.cfg, "box"), "size"))
        vmax = float(np.max(speeds)) * 1.05 if np.size(speeds) else 0.0
        self.plots.update_speeds(speeds, theory_curve(self.cfg, vmax))
        # Pressure is whatever the simulation measured. This window does not compute it.
        pressure = getattr(self.sim, "pressure", None)
        t = self.steps * float(field(field(self.cfg, "integrator"), "dt"))
        if pressure is not None:
            self.plots.add_pressure(t, float(pressure))
        if self.running:
            self.controls.set_status(f"running    t = {t:.3e} s")


def _slider_start():
    """Slider positions taken from configs/default.yaml, when it loads."""
    try:
        cfg = load_repo_config()
        return (
            field(field(cfg, "gas"), "temperature"),
            field(field(cfg, "particles"), "n_sim"),
            field(field(cfg, "box"), "walls"),
        )
    except Exception:
        return 273, 500, "specular"


def main():
    pg.setConfigOptions(background="#1a1d24", foreground="#d5d8de", antialias=False)
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.resize(1200, 740)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
