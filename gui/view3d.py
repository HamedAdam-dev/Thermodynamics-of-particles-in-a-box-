"""3D particles coloured by speed, inside a box outline.

Positions are divided by the box width, so the box is 1 unit wide on screen
whether it is 10 cm or 72 nm. At most DRAW_MAX particles are sent to the GPU.
"""

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl

DRAW_MAX = 5000

_LUT = pg.colormap.get("viridis").getLookupTable(nPts=256, alpha=True)
_LUT = np.ascontiguousarray(_LUT, dtype=np.float32) / 255.0


class ParticleView(gl.GLViewWidget):
    def __init__(self):
        super().__init__()
        self.setBackgroundColor("#1a1d24")
        self.setCameraPosition(distance=2.6, elevation=22, azimuth=35)
        self.scatter = gl.GLScatterPlotItem(pxMode=True, size=6)
        self.scatter.setGLOptions("opaque")
        self.outline = gl.GLLinePlotItem(
            color=(0.85, 0.88, 0.92, 0.9), width=2, mode="lines", antialias=True
        )
        self.addItem(self.outline)
        self.addItem(self.scatter)
        self._box_key = None
        self.set_box((1.0, 1.0, 1.0))

    def set_box(self, box_size):
        key = tuple(float(x) for x in box_size)
        if key == self._box_key:
            return
        self._box_key = key
        self.outline.setData(pos=box_lines(key))

    def update_particles(self, position, speeds, box_size):
        """Draw sim.state.position (metres) and the matching speeds."""
        self.set_box(box_size)
        pos = np.asarray(position, dtype=np.float64)
        speeds = np.asarray(speeds, dtype=np.float64)
        if len(pos) == 0:
            self.scatter.setData(pos=np.zeros((0, 3), dtype=np.float32))
            return

        width = float(box_size[0])
        pos = pos / width - 0.5 * (np.asarray(box_size, dtype=np.float64) / width)
        if len(pos) > DRAW_MAX:
            stride = (len(pos) + DRAW_MAX - 1) // DRAW_MAX
            pos = pos[::stride]
            speeds = speeds[::stride]

        pos = np.ascontiguousarray(pos, dtype=np.float32)
        self.scatter.setData(pos=pos, color=_speed_colors(speeds))


def _speed_colors(speeds):
    peak = float(np.percentile(speeds, 98)) if speeds.size else 1.0
    if peak <= 0.0:
        peak = 1.0
    index = np.clip(speeds / peak * 255.0, 0, 255).astype(np.int32)
    return _LUT[index]


def box_lines(size):
    """12 edges of the box, centred at the origin, with width scaled to 1."""
    span = np.asarray(size, dtype=np.float64) / float(size[0])
    lo, hi = -0.5 * span, 0.5 * span
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    corners = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    return np.vstack([corners[[i, j]] for i, j in edges])
