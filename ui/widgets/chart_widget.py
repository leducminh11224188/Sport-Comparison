"""
ChartWidget — Embed matplotlib Figure vào Qt widget.
"""
from PyQt5.QtWidgets import QWidget, QVBoxLayout
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)
import matplotlib.pyplot as plt


class ChartWidget(QWidget):
    def __init__(self, figure: plt.Figure = None, show_toolbar: bool = False, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        if figure is None:
            figure, _ = plt.subplots()

        self.canvas = FigureCanvas(figure)
        if show_toolbar:
            toolbar = NavigationToolbar(self.canvas, self)
            layout.addWidget(toolbar)
        layout.addWidget(self.canvas)

    def update_figure(self, figure: plt.Figure):
        """Thay Figure mới vào widget."""
        self.canvas.figure = figure
        self.canvas.draw()
