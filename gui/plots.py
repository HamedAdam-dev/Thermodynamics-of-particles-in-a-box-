"""Live speed histogram against the Maxwell–Boltzmann curve, and pressure vs time."""

from collections import deque

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets

from gasbox.constants import K_B

_BINS = 40
_PRESSURE_POINTS = 1800  # about 30 s at 60 frames per second

def _theory_pdf():
    """Use gasbox.theory.mb_speedpdf once that module is implemented."""
    try:
        from gasbox.theory import mb_speedpdf
    except Exception:
        return None
    return mb_speedpdf


_MB = _theory_pdf()


class PlotPanel(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.speed_plot = pg.PlotWidget()
        self.speed_plot.setLabel("bottom", "speed", units="m/s")
        self.speed_plot.setLabel("left", "number")
        self.speed_plot.addLegend()
        self.bars = pg.BarGraphItem(
            x=np.array([0.0]),
            height=np.array([0.0]),
            width=0.0,
            brush=pg.mkBrush(70, 150, 230, 170),
        )
        self.speed_plot.addItem(self.bars)
        self.mb_curve = self.speed_plot.plot(
            pen=pg.mkPen("#ffb000", width=2), name="Maxwell–Boltzmann"
        )

        self.pressure_plot = pg.PlotWidget()
        self.pressure_plot.setLabel("bottom", "time", units="s")
        self.pressure_plot.setLabel("left", "pressure", units="Pa")
        self.pressure_curve = self.pressure_plot.plot(pen=pg.mkPen("#7CFF6B", width=2))
        self._time = deque(maxlen=_PRESSURE_POINTS)
        self._pressure = deque(maxlen=_PRESSURE_POINTS)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.speed_plot)
        layout.addWidget(self.pressure_plot)

    def update_speeds(self, speeds, temperature, mass):
        speeds = np.asarray(speeds, dtype=float)
        if speeds.size == 0:
            return

        if mass is not None and temperature > 0:
            most_probable = np.sqrt(2.0 * K_B * temperature / mass)
            vmax = 4.0 * most_probable
        else:
            vmax = float(speeds.max()) * 1.05
        if vmax <= 0:
            vmax = 1.0

        counts, edges = np.histogram(speeds, bins=_BINS, range=(0.0, vmax))
        centres = 0.5 * (edges[:-1] + edges[1:])
        width = float(edges[1] - edges[0])
        self.bars.setOpts(x=centres, height=counts, width=width * 0.92)
        self.speed_plot.setXRange(0.0, vmax, padding=0.02)

        if mass is None or temperature <= 0:
            self.mb_curve.setData([], [])
            return
        grid = np.linspace(0.0, vmax, 200)
        pdf = mb_pdf(grid, temperature, mass)
        self.mb_curve.setData(grid, pdf * speeds.size * width)

    def add_pressure(self, time, pressure):
        if not np.isfinite(pressure):
            return
        self._time.append(float(time))
        self._pressure.append(float(pressure))
        self.pressure_curve.setData(self._time, self._pressure)

    def clear_pressure(self):
        self._time.clear()
        self._pressure.clear()
        self.pressure_curve.setData([], [])
