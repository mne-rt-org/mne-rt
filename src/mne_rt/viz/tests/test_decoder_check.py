"""check_decoder: the calibration's result and the three buttons."""

from types import SimpleNamespace

import mne
import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("_destroy_widgets")


def _session(cv):
    info = mne.create_info(["C3", "Cz", "C4"], 256.0, "eeg")
    events = np.c_[np.arange(10) * 128, np.zeros(10, int), [1, 2] * 5]
    epochs = mne.EpochsArray(
        np.zeros((10, 3, 256)), info, events, event_id={"right": 1, "left": 2}, verbose=False
    )
    return SimpleNamespace(calibration_epochs=epochs, decoder=object(), decoder_cv=cv)


@pytest.mark.parametrize("choice", ["feedback", "again", "cancel"])
def test_each_button_returns_its_choice(choice):
    from mne_rt.viz.decoder_check import _make_dialog

    cv = {"accuracy": 0.85, "std": 0.05, "chance": 0.5, "n_epochs": {}}
    dialog = _make_dialog(_session(cv))
    assert dialog.choice == "cancel"  # closing the window cancels
    dialog.buttons[choice].click()
    assert dialog.choice == choice
    assert dialog.accuracy.text() == "85 % ± 5 %"
    assert "Close to chance" not in dialog.hint.text()


@pytest.mark.parametrize(
    "cv, shown, hint",
    [
        ({"accuracy": 0.55, "std": 0.1, "chance": 0.5, "n_epochs": {}}, "55 % ± 10 %", "chance"),
        (None, "not measured", "Too few epochs"),
    ],
)
def test_a_weak_or_unmeasured_decoder_says_so(cv, shown, hint):
    from mne_rt.viz.decoder_check import _make_dialog

    dialog = _make_dialog(_session(cv))
    assert dialog.accuracy.text() == shown
    assert hint in dialog.hint.text()


def test_refused_before_fitting():
    from mne_rt.viz import check_decoder

    with pytest.raises(RuntimeError, match="fit_decoder"):
        check_decoder(SimpleNamespace(calibration_epochs=None, decoder=None))
