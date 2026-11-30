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


def style_axes(plot, px: float = 1.0, *, values: bool = True) -> None:
    """Left and bottom spines, ticks and their text, on a pyqtgraph PlotItem.

    ``values=False`` keeps the bottom axis's line but not its tick labels, for
    a plot stacked above another that labels the shared time axis.
    """
    import pyqtgraph as pg

    font = ui_font()
    spine = pg.mkPen(SPINE, width=2.0 * px)
    # Ticks and grid lines are drawn with the tick pen: 1 device pixel, so the
    # spine's width does not thicken the grid.
    tick = pg.mkPen(SPINE, width=1)
    for name in ("left", "bottom"):
        ax = plot.getAxis(name)
        # setTextPen recolours the axis title too: a title set before keeps its own.
        title_color = ax.labelStyle.get("color")
        ax.setPen(spine)
        ax.setTickPen(tick)
        ax.setTextPen(pg.mkPen(TICK_TEXT))
        if title_color is not None:
            ax.labelStyle["color"] = title_color
            ax._updateLabel()
        ax.enableAutoSIPrefix(False)  # 0.7, not 700 (x0.001)
        if name == "bottom" and not values:
            ax.setStyle(showValues=False, tickLength=0)
        else:
            ax.setStyle(tickFont=font, tickLength=6, tickTextOffset=8)
    plot.hideAxis("top")
    plot.hideAxis("right")


def fit_left_axis(plot, labels, minimum: int = 80) -> None:
    """Widen the left axis to its widest tick label: pyqtgraph drops, rather
    than clips, a label that does not fit."""
    from qtpy.QtGui import QFontMetricsF

    metrics = QFontMetricsF(ui_font())
    widest = max((metrics.horizontalAdvance(str(t)) for t in labels), default=0.0)
    plot.getAxis("left").setWidth(max(minimum, int(widest) + 6 + 8 + 8))  # + tick, offset, margin


def axis_label(plot, side: str, text: str, units: str | None = None, color: str = LABEL_TEXT):
    """An axis label in the theme's label size."""
    kwargs = {"units": units} if units else {}
    plot.setLabel(side, text, color=color, **{"font-size": f"{LABEL_PT}pt"}, **kwargs)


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
