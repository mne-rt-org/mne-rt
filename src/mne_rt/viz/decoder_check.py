"""The decoder check: a calibration's result, and the choice to start feedback."""

from __future__ import annotations

from mne_rt.viz import _panel

_CHOICES = ("feedback", "again", "cancel")


def _make_dialog(nf):
    from qtpy.QtWidgets import QApplication, QDialog, QLabel, QPushButton, QVBoxLayout

    app = QApplication.instance() or QApplication([])

    class DecoderCheck(QDialog):
        """How many epochs each condition has, the decoder's cross-validated
        accuracy, and buttons to start feedback, calibrate again or cancel."""

        def __init__(self) -> None:
            super().__init__()
            self._app = app  # a QApplication made here lives as long as the window
            self.choice = "cancel"
            self.setWindowTitle("Decoder check")
            self.setStyleSheet(_panel.QSS)
            layout = QVBoxLayout(self)

            epochs = nf.calibration_epochs
            counts = {c: len(epochs[c]) for c in epochs.event_id}
            box = _panel.group(layout, "Calibration epochs")
            for condition, n in counts.items():
                w, lay = _panel.row(self)
                lay.addWidget(_panel.key_label(condition, w))
                lay.addWidget(_panel.value_label(str(n), w))
                box.addWidget(w)

            box = _panel.group(layout, "Cross-validated accuracy")
            cv = getattr(nf, "decoder_cv", None)
            if cv is None:
                text, hint = "not measured", "Too few epochs per condition to cross-validate."
            else:
                text = f"{100 * cv['accuracy']:.0f} % ± {100 * cv['std']:.0f} %"
                hint = f"Chance is {100 * cv['chance']:.0f} %."
                if cv["accuracy"] - cv["std"] <= cv["chance"]:
                    hint += " Close to chance: check the cues, the channels and the signal."
            w, lay = _panel.row(self)
            lay.addWidget(_panel.key_label("accuracy", w))
            self.accuracy = _panel.value_label(text, w)
            lay.addWidget(self.accuracy)
            box.addWidget(w)
            self.hint = QLabel(hint, self)
            self.hint.setWordWrap(True)
            self.hint.setStyleSheet(f"color:{_panel.HINT};")
            box.addWidget(self.hint)

            w, lay = _panel.row(self, spacing=8)
            self.buttons = {}
            for choice, label in zip(_CHOICES, ("Start feedback", "Calibrate again", "Cancel")):
                button = QPushButton(label, w)
                button.clicked.connect(lambda _=False, c=choice: self._choose(c))
                lay.addWidget(button)
                self.buttons[choice] = button
            self.buttons["feedback"].setDefault(True)
            layout.addWidget(w)

        def _choose(self, choice: str) -> None:
            self.choice = choice
            self.accept() if choice == "feedback" else self.reject()

    return DecoderCheck()


def check_decoder(nf) -> str:
    """Show a calibration's result and ask whether to start feedback.

    A window with the epochs each condition has and the decoder's
    cross-validated accuracy against chance, from
    :meth:`~mne_rt.RTStream.record_calibration` and
    :meth:`~mne_rt.RTStream.fit_decoder`, and three buttons. It blocks until
    one is pressed or the window is closed.

    Parameters
    ----------
    nf : instance of RTStream
        The session, after :meth:`~mne_rt.RTStream.fit_decoder`.

    Returns
    -------
    choice : str
        ``"feedback"`` (Start feedback), ``"again"`` (Calibrate again) or
        ``"cancel"`` (Cancel, or the window closed).

    Examples
    --------
    >>> from mne_rt.viz import check_decoder
    >>> choice = "again"
    >>> while choice == "again":  # doctest: +SKIP
    ...     nf.record_calibration(120)
    ...     nf.fit_decoder()
    ...     choice = check_decoder(nf)
    >>> if choice == "feedback":  # doctest: +SKIP
    ...     nf.record_main(duration=300, modality="decode")

    .. versionadded:: 1.4.0
    """
    from mne_rt.viz import require_qt

    if getattr(nf, "calibration_epochs", None) is None or getattr(nf, "decoder", None) is None:
        raise RuntimeError("Call record_calibration() and fit_decoder() before check_decoder().")
    require_qt("check_decoder")
    dialog = _make_dialog(nf)
    dialog.exec()
    return dialog.choice
