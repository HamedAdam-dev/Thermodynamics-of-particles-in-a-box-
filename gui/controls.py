"""Sliders for temperature, particle number and wall type, plus run buttons."""

from PySide6 import QtCore, QtWidgets

WALLS = ("specular", "diffuse", "periodic")


class Controls(QtWidgets.QWidget):
    """T, N and wall controls. A released slider emits settings_changed."""

    settings_changed = QtCore.Signal()
    start_clicked = QtCore.Signal()
    pause_clicked = QtCore.Signal()
    reset_clicked = QtCore.Signal()

    def __init__(self, temperature=273, number=500, wall="specular"):
        super().__init__()
        number = int(number)
        wall_index = WALLS.index(wall) if wall in WALLS else 0
        self.temperature = _slider(20, 1500, int(round(float(temperature))))
        self.number = _slider(10, max(10_000, number), number)
        self.wall = _slider(0, len(WALLS) - 1, wall_index)
        self.wall.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)
        self.wall.setTickInterval(1)
        self.wall.setPageStep(1)

        self.temperature_label = QtWidgets.QLabel()
        self.number_label = QtWidgets.QLabel()
        self.wall_label = QtWidgets.QLabel()
        self.status = QtWidgets.QLabel("paused")

        for slider in (self.temperature, self.number, self.wall):
            slider.valueChanged.connect(self._on_value)
            slider.sliderReleased.connect(self.settings_changed)
        self._refresh_labels()

        start = QtWidgets.QPushButton("Start")
        pause = QtWidgets.QPushButton("Pause")
        reset = QtWidgets.QPushButton("Reset")
        start.clicked.connect(self.start_clicked)
        pause.clicked.connect(self.pause_clicked)
        reset.clicked.connect(self.reset_clicked)

        sliders = QtWidgets.QHBoxLayout()
        sliders.addLayout(_column("T", self.temperature, self.temperature_label))
        sliders.addLayout(_column("N", self.number, self.number_label))
        sliders.addLayout(_column("walls", self.wall, self.wall_label))

        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(start)
        buttons.addWidget(pause)
        buttons.addWidget(reset)
        buttons.addWidget(self.status, stretch=1)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 8)
        layout.addLayout(sliders)
        layout.addLayout(buttons)

    def values(self):
        """Return (temperature in K, particle count, wall name)."""
        return (
            float(self.temperature.value()),
            int(self.number.value()),
            WALLS[self.wall.value()],
        )

    def set_status(self, text):
        self.status.setText(text)

    def _on_value(self):
        self._refresh_labels()
        # Arrow keys change the value with the mouse released. A drag emits
        # settings_changed once, from sliderReleased, so we don't rebuild
        # the gas on every pixel of the slider.
        if not any(s.isSliderDown() for s in (self.temperature, self.number, self.wall)):
            self.settings_changed.emit()

    def _refresh_labels(self):
        self.temperature_label.setText(f"{self.temperature.value()} K")
        self.number_label.setText(f"{self.number.value()}")
        self.wall_label.setText(WALLS[self.wall.value()])


def _slider(low, high, value):
    slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
    slider.setRange(low, high)
    slider.setValue(value)
    return slider


def _column(title, slider, value_label):
    header = QtWidgets.QHBoxLayout()
    header.addWidget(QtWidgets.QLabel(title))
    header.addStretch(1)
    header.addWidget(value_label)
    column = QtWidgets.QVBoxLayout()
    column.addLayout(header)
    column.addWidget(slider)
    return column
