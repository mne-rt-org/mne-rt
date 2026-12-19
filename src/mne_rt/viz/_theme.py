"""The look the pyqtgraph viewers share: colours, fonts and axes.

One place for what RawPlot, EpochPlot, NFPlot and ConnectivityPlot each
styled for themselves: the left and bottom spines only, brighter ticks and
labels in the system font, and line widths that keep their weight on a HiDPI
screen.

The pens are sized for the screen a viewer opens on: one moved to a screen of
another pixel density keeps them until it is rebuilt.
"""

from __future__ import annotations

BG = "#0d0d1a"
FG = "#b0b0c8"
DIM = "#3a3a5c"
SPINE = "#55557a"
TICK_TEXT = "#c8c8e0"
LABEL_TEXT = "#d8d8ec"

# NFPlot's combiner parts: their fill's opacity (0-255), and the colour of a
# part no modality accounts for.
PART_ALPHA = 110
PART_OTHER = "#8888aa"

# Curves drawn together (one per channel, say): distinct on the dark background.
SERIES = [
    "#ffb74d",
    "#81c784",
    "#e57373",
    "#ba68c8",
    "#fff176",
    "#4db6ac",
    "#f06292",
    "#a1887f",
]

TICK_PT = 10.5
LABEL_PT = 11


def ui_font(size: float = TICK_PT):
    """The system's UI font at ``size`` points, antialiased and hinted."""
    from qtpy.QtGui import QFont
    from qtpy.QtWidgets import QApplication

    font = QFont(QApplication.font())
    font.setPointSizeF(size)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    font.setHintingPreference(QFont.HintingPreference.PreferFullHinting)
    return font


def pixel_ratio(widget=None) -> float:
    """Device pixels per logical pixel: pyqtgraph sizes its pens in device
    pixels, so a width is multiplied by this to keep its weight on HiDPI."""
    if widget is not None:
        try:
            return max(1.0, float(widget.devicePixelRatioF()))
        except Exception:
            pass
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance()
    return max(1.0, float(app.devicePixelRatio())) if app is not None else 1.0


def style_axis(ax, px: float = 1.0, *, values: bool = True, size: float = TICK_PT) -> None:
    """One pyqtgraph AxisItem: its spine, ticks and tick labels.

    ``values=False`` keeps the line and ticks but not their labels.
    """
    import pyqtgraph as pg

    # setTextPen recolours the axis title too: a title set before keeps its own.
    title_color = ax.labelStyle.get("color")
    ax.setPen(pg.mkPen(SPINE, width=2.0 * px))
    # Ticks and grid lines are drawn with the tick pen: 1 device pixel, so the
    # spine's width does not thicken the grid.
    ax.setTickPen(pg.mkPen(SPINE, width=1))
    ax.setTextPen(pg.mkPen(TICK_TEXT))
    # 0.7, not 700 (x0.001). Turning the prefix off computes it once more first:
    # on a unit-less axis already showing 0-1, that locked in a x1000 scale
    # (the connectivity trend read 0-900). No range left for it to apply to.
    if hasattr(ax, "setSIPrefixEnableRanges"):  # pyqtgraph >= 0.14; 0.13 kept scale 1
        ax.setSIPrefixEnableRanges(())
    ax.enableAutoSIPrefix(False)
    if values:
        ax.setStyle(showValues=True, tickFont=ui_font(size), tickLength=6, tickTextOffset=8)
    else:
        ax.setStyle(showValues=False, tickLength=0)
    if title_color is not None:
        ax.labelStyle["color"] = title_color
        ax._updateLabel()


def style_axes(plot, px: float = 1.0, *, values: bool = True) -> None:
    """Left and bottom spines, ticks and their text, on a pyqtgraph PlotItem.

    ``values=False`` keeps the bottom axis's line but not its tick labels, for
    a plot stacked above another that labels the shared time axis.
    """
    style_axis(plot.getAxis("left"), px)
    style_axis(plot.getAxis("bottom"), px, values=values)
    plot.hideAxis("top")
    plot.hideAxis("right")


def linked_axis(orientation: str, view, px: float = 1.0, *, values: bool = True, size=TICK_PT):
    """A themed axis of its own, linked to ``view``, for a layout cell.

    Stacked or gridded plots each with axes of their own come out in unequal
    sizes, as the axes take their room from the plot they are on: given their
    own row or column of the layout instead, every plot's view is the same size.
    """
    import pyqtgraph as pg

    axis = pg.AxisItem(orientation)
    axis.linkToView(view)
    style_axis(axis, px, values=values, size=size)
    return axis


def fit_left_axis(plot, labels, minimum: int = 80) -> None:
    """Widen the left axis to its widest tick label: pyqtgraph drops, rather
    than clips, a label that does not fit."""
    from qtpy.QtGui import QFontMetricsF

    metrics = QFontMetricsF(ui_font())
    widest = max((metrics.horizontalAdvance(str(t)) for t in labels), default=0.0)
    plot.getAxis("left").setWidth(max(minimum, int(widest) + 6 + 8 + 8))  # + tick, offset, margin


def axis_title(size: float = LABEL_PT, color: str = LABEL_TEXT) -> dict:
    """The style of an axis title, for ``setLabel(text, units, **axis_title())``."""
    return {"color": color, "font-size": f"{size}pt"}


def axis_label(
    plot, side: str, text: str, units: str | None = None, color: str = LABEL_TEXT, size=LABEL_PT
):
    """An axis label in the theme's label size."""
    kwargs = {"units": units} if units else {}
    plot.setLabel(side, text, **axis_title(size, color), **kwargs)


def add_legend(plot, offset=(14, 14)):
    """A borderless legend over a translucent background."""
    import pyqtgraph as pg

    return plot.addLegend(
        offset=offset,
        labelTextSize=f"{TICK_PT}pt",
        labelTextColor=LABEL_TEXT,
        brush=pg.mkBrush(13, 13, 26, 200),
        verSpacing=-2,
        horSpacing=14,
    )


_GRID_CLASS = None


def show_grid(plot, *, x: bool = True, y: bool = True, alpha: float = 0.3):
    """Grid lines at the axes' ticks, drawn behind the data; returns the item.

    PlotItem.showGrid draws the grid inside the axes, whose area then covers the
    plot: every new trace repaints both axes, tick labels included, 7 ms each
    on a HiDPI screen. Here the axes stay untouched and the lines are kept as a
    picture until the axes' ticks or the view's size change. Hide it with
    ``setVisible``; ``PlotItem.clear()`` removes it, as it does every item.
    """
    global _GRID_CLASS
    if _GRID_CLASS is None:
        import pyqtgraph as pg
        from qtpy.QtCore import QLineF
        from qtpy.QtGui import QPainter, QPicture

        class _Grid(pg.GraphicsObject):
            def __init__(self, plot, axes, alpha):
                super().__init__()
                self._vb = plot.getViewBox()
                self._axes = axes  # (index in viewRange, AxisItem)
                self._alpha = alpha
                self._picture = None
                self._key = None
                self.setZValue(-1000)
                self._vb.sigRangeChanged.connect(self._invalidate)
                self._vb.sigResized.connect(self._invalidate)

            def _invalidate(self, *_):
                self.prepareGeometryChange()
                self._picture = None
                self.update()

            def boundingRect(self):
                return self._vb.viewRect()

            def _ticks(self):
                ticks = []
                for dim, axis in self._axes:
                    lo, hi = self._vb.viewRange()[dim]
                    size = self._vb.width() if dim == 0 else self._vb.height()
                    levels = [list(v) for _, v in axis.tickValues(lo, hi, size)]
                    ticks.append((dim, axis, size, levels))
                return ticks

            def paint(self, painter, *_):
                # The ticks also move without the range changing (setTickSpacing).
                ticks = self._ticks()
                rect = self._vb.viewRect()
                key = (rect.getRect(), [(d, s, lv) for d, _, s, lv in ticks])
                if self._picture is None or key != self._key:
                    self._key = key
                    self._picture = QPicture()
                    p = QPainter(self._picture)
                    for dim, axis, size, levels in ticks:
                        for level, values in enumerate(levels):
                            # As the axes fade their grid: finer levels and denser
                            # lines fainter.
                            fade = min(1.0, max(0.0, 0.05 * size / (len(values) + 1)))
                            color = axis.tickPen().color()
                            color.setAlphaF(min(1.0, self._alpha * fade / (level + 1)))
                            pen = pg.mkPen(color, width=1)
                            pen.setCosmetic(True)
                            p.setPen(pen)
                            for v in values:
                                if dim == 0:
                                    p.drawLine(QLineF(v, rect.top(), v, rect.bottom()))
                                else:
                                    p.drawLine(QLineF(rect.left(), v, rect.right(), v))
                    p.end()
                self._picture.play(painter)

        _GRID_CLASS = _Grid
    plot.showGrid(x=False, y=False)
    axes = [(0, plot.getAxis("bottom"))] * x + [(1, plot.getAxis("left"))] * y
    grid = _GRID_CLASS(plot, axes, alpha)
    plot.addItem(grid, ignoreBounds=True)
    return grid
