"""Helpers shared by the RTStream tests."""

from __future__ import annotations

import numpy as np


def _make_rt_stream(tmp_path, **kwargs):
    from mne_rt import RTStream

    defaults = dict(
        subject_id="sub01",
        session="01",
        subjects_dir=str(tmp_path),
        montage="easycap-M1",
    )
    defaults.update(kwargs)
    return RTStream(**defaults)


def _prepared_modality(stream, name, params=None, n_times=None, *, instance=None):
    """``name`` checked and prepared on ``stream`` as record_main does it.

    ``params`` are ``modality_params``, nested or flat; ``instance`` names the
    instance whose parameters to take from them (``"microstates@A"``).
    """
    import mne

    from mne_rt._modality import SessionContext, check_needs, make_modality
    from mne_rt._params import get_params

    params = get_params(None, name, params or {}, instance=instance)
    modality = make_modality(stream, name, params)
    info, sfreq = stream.rec_info, stream.rec_info["sfreq"]
    rows = stream._acquired_ch_names()  # the windows' rows: bads left out
    if rows != list(info["ch_names"]):
        info = mne.pick_info(info, [info["ch_names"].index(ch) for ch in rows])
    ctx = SessionContext(
        name=instance or name,
        base=name,
        params=params,
        sfreq=sfreq,
        info=info,
        n_times=n_times or int(round(stream.winsize * sfreq)),
        picks=getattr(stream, "picks", None),
        stream=stream,
    )
    check_needs(modality, ctx)
    modality._nf_for_session(ctx)
    modality.prepare(ctx)
    return modality


def _make_baseline_raw(n_channels=8, sfreq=256.0, duration=2.0):
    import mne

    rng = np.random.default_rng(0)
    info = mne.create_info(
        ch_names=[f"EEG{i:03d}" for i in range(n_channels)], sfreq=sfreq, ch_types="eeg"
    )
    data = rng.standard_normal((n_channels, int(sfreq * duration))) * 1e-6
    return mne.io.RawArray(data, info, verbose=False)


def _make_array_data(info, duration=8.0):
    rng = np.random.default_rng(0)
    n_samples = int(duration * info["sfreq"])
    return rng.standard_normal((len(info["ch_names"]), n_samples)) * 1e-6


def _failing_after(n_ok, exc, cls=None):
    """A modality named ``"failing"``: ``n_ok`` good windows of 1.0, then ``exc``.

    A subclass of the built-in ``cls`` (SensorPower by default), so it is prepared
    as that one is. The count is shared by the session's copies of it.
    """
    from mne_rt.modalities import SensorPower

    calls = {"n": 0}

    class Failing(cls or SensorPower):
        name = "failing"

        def __call__(self, window):
            calls["n"] += 1
            if calls["n"] > n_ok:
                raise exc
            return 1.0

    return Failing()


_HEADLESS = {"viewers": []}


class _CountingProtocol:
    """Records how many times it was evaluated, and with what."""

    def __init__(self, threshold=0.0):
        self.current_threshold = threshold
        self.values = []

    def evaluate(self, value):
        self.values.append(float(value))
        return (float(value) > self.current_threshold, abs(float(value)))
