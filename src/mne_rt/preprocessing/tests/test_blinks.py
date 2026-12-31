"""Tests for mne_rt.preprocessing._blinks."""

import numpy as np
import pytest

from mne_rt.preprocessing._blinks import create_blink_template, remove_blinks_lms


def test_create_blink_template_without_iclabel_backend_fails_fast(monkeypatch):
    """Plain-install regression (#205): with neither onnxruntime nor PyTorch
    importable, fail with install instructions before fitting ICA (``raw`` is
    None here, so any later failure would look completely different)."""
    import importlib.util

    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name in {"onnxruntime", "torch"}:
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    with pytest.raises(ImportError, match="onnxruntime"):
        create_blink_template(None)


def test_create_blink_template_runs_with_iclabel_backend():
    """The plain-install path (#205): with a backend present, template
    creation runs ICA + ICLabel to completion. Whether this synthetic blink
    clears the 0.5 probability threshold is ICLabel's call, so accept either
    ``None`` or a finite topography of the right shape."""
    import mne

    from mne_rt.preprocessing._blinks import _has_iclabel_backend

    if not _has_iclabel_backend():
        pytest.skip("no ICLabel backend (onnxruntime/torch) installed")
    rng = np.random.default_rng(0)
    sfreq = 256.0
    data = rng.normal(0, 1e-6, (8, int(10 * sfreq)))
    t = np.arange(data.shape[1]) / sfreq
    blink = np.exp(-0.5 * ((t - 5.0) / 0.08) ** 2)
    data[0] += 100e-6 * blink
    data[1] += 50e-6 * blink
    info = mne.create_info(["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"], sfreq, "eeg")
    info.set_montage("easycap-M1", on_missing="ignore")
    raw = mne.io.RawArray(data, info, verbose=False)
    template = create_blink_template(raw, max_iter=100, n_components=4)
    if template is not None:
        assert template.shape == (8,)
        assert np.all(np.isfinite(template))


# remove_blinks_lms


def test_remove_blinks_lms_is_one_adaptive_lms_filter():
    """The one-off form of AdaptiveLMSFilter, tested in test_lms.py."""
    from mne_rt.preprocessing.lms import AdaptiveLMSFilter

    data = np.random.default_rng(0).standard_normal((6, 500))
    kwargs = dict(ref_ch_idx=1, n_taps=3, mu=0.05, sfreq=256.0)
    np.testing.assert_array_equal(
        remove_blinks_lms(data, **kwargs), AdaptiveLMSFilter(**kwargs).transform(data)
    )
