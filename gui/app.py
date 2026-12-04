"""Main window. Run with: python gui/app.py

The window does no physics of its own. It builds a config, calls Simulation.step,
and reads state.position and state.speeds. A slider release builds a new config
and a new Simulation. The Maxwell–Boltzmann curve is whatever gasbox.theory
returns; this file does not evaluate it.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from controls import Controls
from plots import PlotPanel
from view3d import ParticleView

# One step of the default 10 cm box. Five of these per frame is a visible pace.
DT = 1.0e-6
BOX = (0.1, 0.1, 0.1)
SPECIES = "N2"
STEPS_PER_FRAME = 5
FRAME_MS = 16  # about 60 frames per second


def make_config(temperature, n, walls):
    """Attribute names match configs/*.yaml, so Simulation can read either."""
    temperature = float(temperature)
    return SimpleNamespace(
        run=SimpleNamespace(name="gui", seed=1),
        gas=SimpleNamespace(
            species=SPECIES,
            diameter=None,
            temperature=temperature,
            pressure=None,
            number_density=None,
        ),
        box=SimpleNamespace(size=BOX, walls=walls, wall_temperature=temperature),
        particles=SimpleNamespace(
            n_sim=int(n),
            weight=1,
            collisions=False,
            collision_diameter=None,
        ),
        integrator=SimpleNamespace(method="time_step", dt=DT),
        diagnostics=SimpleNamespace(pressure_window=1.0e-3, sample_every=10),
    )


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
        density = mb_speedpdf(grid, cfg.gas.temperature, get_species(cfg.gas.species)["mass"])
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
        self.controls = Controls()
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
        cfg = make_config(temperature, n, walls)
        try:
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
        self.view.update_particles(state.position, speeds, self.cfg.box.size)
        vmax = float(np.max(speeds)) * 1.05 if np.size(speeds) else 0.0
        self.plots.update_speeds(speeds, theory_curve(self.cfg, vmax))
        # Pressure is whatever the simulation measured. This window does not compute it.
        pressure = getattr(self.sim, "pressure", None)
        t = self.steps * self.cfg.integrator.dt
        if pressure is not None:
            self.plots.add_pressure(t, float(pressure))
        if self.running:
            self.controls.set_status(f"running    t = {t:.3e} s")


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
