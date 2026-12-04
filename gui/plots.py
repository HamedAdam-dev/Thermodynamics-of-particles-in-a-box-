"""Live speed histogram, an optional reference curve, and pressure vs time.

Nothing here is computed from temperature or mass. The histogram counts
the speeds it is given. The reference curve, if any, is passed in already
evaluated (gasbox.theory owns the Maxwell–Boltzmann formula).
"""

from collections import deque

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets

_BINS = 40
_PRESSURE_POINTS = 1800  # about 30 s at 60 frames per second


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

    def update_speeds(self, speeds, curve=None):
        """Histogram `speeds`. `curve` is (x, y) in the same units as the bars, or None."""
        speeds = np.asarray(speeds, dtype=float)
        if speeds.size == 0:
            return

        vmax = float(speeds.max()) * 1.05
        if curve is not None:
            vmax = max(vmax, float(np.max(curve[0])))
        if vmax <= 0.0:
            vmax = 1.0

        counts, edges = np.histogram(speeds, bins=_BINS, range=(0.0, vmax))
        centres = 0.5 * (edges[:-1] + edges[1:])
        width = float(edges[1] - edges[0])
        self.bars.setOpts(x=centres, height=counts, width=width * 0.92)
        self.speed_plot.setXRange(0.0, vmax, padding=0.02)
        if curve is None:
            self.mb_curve.setData([], [])
        else:
            grid, density = curve
            # Put the density on the same scale as the bars (particles per bar).
            self.mb_curve.setData(grid, np.asarray(density, dtype=float) * speeds.size * width)

    def add_pressure(self, time, pressure):
        self._time.append(float(time))
        self._pressure.append(float(pressure))
        self.pressure_curve.setData(self._time, self._pressure)

    def clear_pressure(self):
        self._time.clear()
        self._pressure.clear()
        self.pressure_curve.setData([], [])
