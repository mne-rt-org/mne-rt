"""The side panel the viewers share: RawPlot's look.

Its stylesheet, colours and the small widgets a panel is built from, so that
every viewer's controls look alike: titled groups on a dark navy panel, the
values they set in light blue.
"""

from __future__ import annotations

BG = "#1a1a2e"  # the panel, and the window around the plots
BORDER = "#2a2a4a"
TEXT = "#b0b0c8"
DIM = "#8888aa"  # counts and secondary values
HINT = "#7a7a9a"
VALUE = "#7ec8e3"  # the value a control sets
ACCENT = "#4fc3f7"  # selected sensors
# A channel's signal quality, and the session's state: running, paused.
GOOD = "#81c784"
FLAT = "#ffb74d"
NOISY = "#e57373"

QSS = """
QMainWindow, QWidget {
    background-color: #1a1a2e;
    color: #e0e0e0;
    font-family: "Segoe UI", sans-serif;
}
QPushButton {
    background-color: #16213e;
    color: #d0d0e8;
    border: 1px solid #0f3460;
    border-radius: 5px;
    padding: 5px 10px;
    font-size: 12px;
}
QPushButton:hover  { background-color: #0f3460; }
QPushButton:pressed { background-color: #533483; }
QPushButton:checked {
    background-color: #533483;
    border-color: #a882dd;
    color: #ffffff;
}
QComboBox {
    background-color: #16213e;
    color: #d0d0e8;
    border: 1px solid #0f3460;
    border-radius: 4px;
    padding: 3px 6px;
}
QComboBox QAbstractItemView {
    background-color: #16213e;
    color: #d0d0e8;
    selection-background-color: #0f3460;
}
QDoubleSpinBox, QSpinBox {
    background-color: #16213e;
    color: #d0d0e8;
    border: 1px solid #0f3460;
    border-radius: 4px;
    padding: 2px 4px;
}
QDoubleSpinBox:disabled, QSpinBox:disabled, QComboBox:disabled,
QPushButton:disabled {
    color: #505070;
    border-color: #22223a;
}
QGroupBox {
    border: 1px solid #2a2a4a;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 6px;
    font-weight: bold;
    font-size: 11px;
    color: #8888aa;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
}
QLabel  { color: #b0b0c8; font-size: 11px; }
QCheckBox { color: #b0b0c8; font-size: 11px; }
QScrollArea { border: none; }
QStatusBar { background-color: #0d0d1a; color: #606080; font-size: 10px; }
QScrollBar:vertical {
    background-color: #0d0d1a;
    width: 14px;
    border: none;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background-color: #2a2a4a;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover { background-color: #404060; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background-color: #0d0d1a;
}
"""


def group(layout, title: str):
    """A titled group added to ``layout``; returns the layout to fill it."""
    from qtpy.QtWidgets import QGroupBox, QVBoxLayout

    box = QGroupBox(title)
    inner = QVBoxLayout(box)
    inner.setSpacing(4)
    layout.addWidget(box)
    return inner


def row(parent, spacing: int = 5):
    """A row of widgets: the row and its layout."""
    from qtpy.QtWidgets import QHBoxLayout, QWidget

    w = QWidget(parent)
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 1, 0, 1)
    lay.setSpacing(spacing)
    return w, lay


def value_label(text: str, parent, color: str = VALUE):
    """The value a control sets, right-aligned beside its name."""
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QLabel

    lbl = QLabel(text, parent)
    lbl.setStyleSheet(f"color:{color}; font-size:11px; font-weight:bold;")
    lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return lbl


def key_label(text: str, parent):
    """A control's name."""
    from qtpy.QtWidgets import QLabel

    return QLabel(text, parent)


def slider(parent, lo: int, hi: int, val: int):
    """A horizontal slider over ``lo``..``hi``, set to ``val``."""
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QSlider

    sl = QSlider(Qt.Orientation.Horizontal, parent)
    sl.setRange(lo, hi)
    sl.setValue(val)
    return sl


_ELIDED_LABEL = None


def elided_label(text: str, parent=None):
    """A name cut with "…" to the width its row leaves it, whole in its tooltip.

    For names of any length, such as combined modalities, in a fixed-width
    panel: a plain label widened the panel past its width, and was cut there.

    Parameters
    ----------
    text : str
        The whole name. ``text()`` returns it, and so do its tooltip and its
        accessible name; only what is drawn is cut.
    parent : QWidget | None
        Its parent widget.

    Returns
    -------
    label : QLabel
        The label.
    """
    global _ELIDED_LABEL
    if _ELIDED_LABEL is None:
        from qtpy.QtCore import QEvent, QSize, Qt
        from qtpy.QtWidgets import QLabel, QSizePolicy

        class ElidedLabel(QLabel):
            def __init__(self, text, parent=None):
                super().__init__(parent)
                self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
                self.setText(text)

            def setText(self, text):  # noqa: N802 (Qt's name)
                self._full = text
                self.setToolTip(text)
                self.setAccessibleName(text)
                self._elide()

            def text(self):
                return self._full

            def minimumSizeHint(self):  # noqa: N802 (Qt's name)
                return QSize(0, super().minimumSizeHint().height())

            def resizeEvent(self, event):  # noqa: N802 (Qt's name)
                super().resizeEvent(event)
                self._elide()

            def changeEvent(self, event):  # noqa: N802 (Qt's name)
                super().changeEvent(event)
                # A stylesheet set after the text changes the font it was cut for.
                if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
                    self._elide()

            def _elide(self):
                shown = self.fontMetrics().elidedText(
                    self._full, Qt.TextElideMode.ElideRight, max(self.contentsRect().width(), 0)
                )
                QLabel.setText(self, shown)

        _ELIDED_LABEL = ElidedLabel
    return _ELIDED_LABEL(text, parent)
