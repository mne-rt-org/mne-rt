"""Fixtures shared by every test in mne_rt."""

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _window_settings(tmp_path, monkeypatch):
    """Viewer geometries kept in a temporary file, never the user's own.

    Headless they are not kept at all, but a test that pretends to have a
    screen would otherwise read and write ~/.mne/mne-rt-windows.ini.
    """
    from mne_rt.viz import _layout  # Qt-free until _settings is called

    path = str(tmp_path / "mne-rt-windows.ini")

    def _settings():
        from qtpy.QtCore import QSettings

        return QSettings(path, QSettings.Format.IniFormat)

    monkeypatch.setattr(_layout, "_settings", _settings)
    return path


@pytest.fixture(scope="module")
def meg_info():
    """Return MEG info from MNE sample data, or skip if unavailable."""
    pytest.importorskip("mne")
    try:
        import mne

        data_path = mne.datasets.sample.data_path(download=False, verbose=False)
        fname = data_path / "MEG" / "sample" / "sample_audvis_raw.fif"
        if not fname.exists():
            pytest.skip("MNE sample data not downloaded")
        raw = mne.io.read_raw_fif(fname, preload=False, verbose=False)
        return raw.info
    except Exception:
        pytest.skip("MNE sample data not available")


# A recording and the fsaverage anatomy, for the forward models of the
# source tests (tests/test_source.py) and the inverse-operator tests
# (tools/tests/test_tools.py).


@pytest.fixture(scope="module")
def baseline_raw():
    """A short EEG recording with digitised positions, for forward modelling."""
    mne = pytest.importorskip("mne")
    sfreq = 250.0
    from mne_rt._montage import make_standard_montage

    montage = make_standard_montage("colin27_1020")  # standard_1020 before MNE 1.13
    ch_names = [c for c in montage.ch_names if c not in ("T3", "T4", "T5", "T6")][:32]
    info = mne.create_info(ch_names, sfreq, "eeg")
    info.set_montage(montage)
    rng = np.random.default_rng(0)
    return mne.io.RawArray(
        rng.standard_normal((len(ch_names), int(sfreq * 10))) * 1e-6, info, verbose=False
    )


@pytest.fixture(scope="session")
def fs_subjects_dir():
    mne = pytest.importorskip("mne")
    try:
        fs_dir = mne.datasets.fetch_fsaverage(verbose=False)
    except Exception as exc:  # pragma: no cover - network/OSF dependent
        pytest.skip(f"fsaverage unavailable: {exc}")
    import os.path as op

    return op.dirname(fs_dir)
