"""Deprecated: the simulations are in :mod:`mne_rt.simulation` (until 1.6)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union
from warnings import warn

import mne

from mne_rt import simulation as _simulation


def _moved(old: str, new: str) -> None:
    warn(
        f"mne_rt.tools.{old} is deprecated and will be removed in 1.6: use "
        f"mne_rt.simulation.{new}, as MNE keeps its simulations in mne.simulation.",
        FutureWarning,
        stacklevel=3,
    )


def simulate_raw(
    brain_label: str,
    frequency: float,
    amplitude: float,
    duration: float,
    gap_duration: float,
    n_repetition: int,
    start: float,
    data_type: str = "eeg",
    sfreq: float = 256.0,
    n_eeg_channels: int = 64,
    iir_filter: tuple = (0.2, -0.2, 0.04),
    add_eog_artifacts: bool = True,
    fname_save: Optional[Union[str, Path]] = None,
    verbose: Union[bool, str, None] = None,
) -> mne.io.RawArray:
    """Deprecated: use :func:`mne_rt.simulation.simulate_label_rhythm`.

    .. deprecated:: 1.4.0
       Removed in 1.6. ``fname_save`` is gone: call the result's
       :meth:`~mne.io.Raw.save`.
    """
    _moved("simulate_raw", "simulate_label_rhythm")
    raw = _simulation.simulate_label_rhythm(
        brain_label,
        frequency=frequency,
        amplitude=amplitude,
        duration=duration,
        gap_duration=gap_duration,
        n_repetition=n_repetition,
        start=start,
        data_type=data_type,
        sfreq=sfreq,
        n_eeg_channels=n_eeg_channels,
        iir_filter=iir_filter,
        add_eog_artifacts=add_eog_artifacts,
        verbose=verbose,
    )
    if fname_save is not None:
        raw.save(fname=Path(fname_save), overwrite=True, verbose=verbose)
    return raw


def simulate_nf_session(
    duration: float = 120.0,
    sfreq: float = 256.0,
    n_channels: int = 64,
    alpha_frange: tuple = (8.0, 13.0),
    alpha_amplitude: float = 15e-6,
    background_amplitude: float = 5e-6,
    n_blinks: int = 15,
    blink_amplitude: float = 150e-6,
    muscle_rate: float = 0.05,
    muscle_amplitude: float = 30e-6,
    drift_amplitude: float = 20e-6,
    alpha_reactivity: bool = True,
    nf_epoch_fraction: float = 0.5,
    rng_seed: Optional[int] = None,
    verbose: Union[bool, str, None] = None,
) -> tuple:
    """Deprecated: use :func:`mne_rt.simulation.simulate_nf_session`.

    .. deprecated:: 1.4.0
       Removed in 1.6. ``rng_seed`` is ``rng`` there.
    """
    _moved("simulate_nf_session", "simulate_nf_session")
    return _simulation.simulate_nf_session(
        duration=duration,
        sfreq=sfreq,
        n_channels=n_channels,
        alpha_frange=alpha_frange,
        alpha_amplitude=alpha_amplitude,
        background_amplitude=background_amplitude,
        n_blinks=n_blinks,
        blink_amplitude=blink_amplitude,
        muscle_rate=muscle_rate,
        muscle_amplitude=muscle_amplitude,
        drift_amplitude=drift_amplitude,
        alpha_reactivity=alpha_reactivity,
        nf_epoch_fraction=nf_epoch_fraction,
        rng=rng_seed,
        verbose=verbose,
    )
