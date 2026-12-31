"""Simulated M/EEG recordings, for testing and demonstrating a session offline.

* :func:`simulate_label_rhythm`: a rhythm in a cortical label of ``fsaverage``,
  projected to EEG or MEG sensors by a forward model (needs ``fsaverage``,
  about 700 MB, fetched on first use).
* :func:`simulate_nf_session`: sensor-space EEG with a 1/f background, alpha
  that drops during feedback, blinks, muscle bursts and drift (no download;
  fast enough for tests).
"""

from __future__ import annotations

import inspect
import os
import warnings
from typing import Optional, Union
from warnings import warn

import mne
import numpy as np
from mne.datasets import fetch_fsaverage
from mne.label import select_sources
from mne.simulation import (
    SourceSimulator,
    add_eog,
    add_noise,
)
from mne.simulation import (
    simulate_raw as _mne_simulate_raw,
)

_MEG_AMPLITUDE_SCALE = 1e-12  # 1 pT — typical MEG dipole projection amplitude
_EEG_AMPLITUDE_SCALE = 10e-9  # 10 nV


def simulate_label_rhythm(
    brain_label: str,
    *,
    frequency: float = 10.0,
    amplitude: float = 1.0,
    duration: float = 2.0,
    gap_duration: float = 4.0,
    n_repetition: int = 1,
    start: float = 0.0,
    data_type: str = "eeg",
    sfreq: float = 256.0,
    n_eeg_channels: int = 64,
    iir_filter: Optional[tuple] = (0.2, -0.2, 0.04),
    add_eog_artifacts: bool = True,
    rng=None,
    verbose: Union[bool, str, int, None] = None,
) -> mne.io.RawArray:
    """Simulate an EEG or MEG recording of a rhythm in one cortical label.

    A forward solution is created for the ``fsaverage`` template brain and a
    sinusoidal dipole is injected into the specified cortical label.  The
    signal is projected to sensor space, optionally repeated with inter-epoch
    gaps, sensor noise is added, and the result is returned as an
    :class:`mne.io.RawArray`; :meth:`~mne.io.Raw.save` writes it.

    .. versionadded:: 1.4.0
       It was ``mne_rt.tools.simulate_raw``, renamed as it is not
       :func:`mne.simulation.simulate_raw`.

    Parameters
    ----------
    brain_label : str
        Regexp matching a cortical label in the fsaverage parcellation (e.g.
        ``"bankssts-lh"`` for alpha, ``"precentral-lh"`` for motor).
    frequency : float, default 10.0
        Frequency of the simulated sine wave (Hz).
    amplitude : float, default 1.0
        Amplitude scaling factor.  Multiplied by ``10e-9`` for EEG or
        ``1e-12`` for MEG; pass ``1.0`` for a standard physiological signal.
    duration : float, default 2.0
        Duration of each signal epoch (seconds).
    gap_duration : float, default 4.0
        Time between the onsets of consecutive epochs (seconds), so the
        silence between them is ``gap_duration - duration``. A value below
        ``duration`` overlaps the epochs, which then add up, and warns.
    n_repetition : int, default 1
        Number of epochs to simulate.
    start : float, default 0.0
        Start time of the first epoch (seconds from recording start).
    data_type : {"eeg", "meg"}, default "eeg"
        Sensor modality to simulate.  ``"meg"`` creates a magnetometer
        (gradiometer-free) sensor layout using the ``Vectorview-all`` template.
    sfreq : float, default 256.0
        Sampling frequency (Hz).  Used only when ``data_type="eeg"`` to build
        the synthetic sensor layout.
    n_eeg_channels : {32, 64, 128, 256}, default 64
        Number of EEG channels, laid out by the ``biosemi`` montage of that
        size.  Ignored when ``data_type="meg"``.
    iir_filter : array_like | None, default (0.2, -0.2, 0.04)
        IIR denominator coefficients passed to :func:`mne.simulation.add_noise`;
        ``None`` leaves the noise white.
    add_eog_artifacts : bool, default True
        If ``True``, add simulated EOG blink artefacts.
    rng : None | int | instance of ~numpy.random.Generator, default None
        Seeds the sensor noise and the blinks; ``None`` takes fresh entropy.
    verbose : bool | str | int | None, default None
        Control verbosity of the logging output. If ``None``, use the
        default verbosity level. See :func:`~mne_rt.set_log_level`.

    Returns
    -------
    raw : mne.io.Raw
        The simulated raw recording.

    Raises
    ------
    ValueError
        If ``data_type`` is not ``"eeg"`` or ``"meg"``.

    Notes
    -----
    The function requires the MNE ``fsaverage`` dataset which is downloaded
    automatically on first call via :func:`mne.datasets.fetch_fsaverage`.

    For MEG, a Vectorview-all info template is used (magnetometers + planar
    gradiometers).  For EEG, the ``biosemi`` standard layout with
    ``n_eeg_channels`` channels is used.

    Examples
    --------
    Simulate alpha-band EEG in the left parieto-occipital region::

        from mne_rt.simulation import simulate_label_rhythm
        raw = simulate_label_rhythm(
            "bankssts-lh", frequency=10.0, duration=2.0, gap_duration=3.0, n_repetition=5
        )

    Simulate beta-band MEG over left motor cortex::

        raw = simulate_label_rhythm(
            "precentral-lh",
            frequency=20.0,
            duration=2.0,
            gap_duration=3.0,
            n_repetition=5,
            data_type="meg",
        )
    """
    if n_repetition > 1 and gap_duration < duration:
        warn(
            f"gap_duration ({gap_duration} s) is the time between epoch onsets and is "
            f"shorter than duration ({duration} s): the epochs overlap and add up.",
            UserWarning,
            stacklevel=2,
        )

    if data_type not in ("eeg", "meg"):
        raise ValueError(f"data_type must be 'eeg' or 'meg', got {data_type!r}")

    # One draw each for the noise and the blinks, so they are not one stream.
    # Unseeded, MNE draws as it always did (NumPy's global state before 1.13).
    seeds = [{}, {}]
    if rng is not None:
        draws = np.random.default_rng(rng).integers(2**31, size=2)
        seeds = [_rng_kw(f, int(x)) for f, x in zip((add_noise, add_eog), draws)]
    raw_info = _make_sensor_info(data_type, sfreq, n_eeg_channels)

    # fsaverage source space + forward solution
    fs_dir = fetch_fsaverage(verbose=verbose)
    subjects_dir = os.path.dirname(fs_dir)
    subject = "fsaverage"
    trans = "fsaverage"
    src_fif = os.path.join(fs_dir, "bem", "fsaverage-ico-5-src.fif")
    bem_fif = os.path.join(fs_dir, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")

    fwd = mne.make_forward_solution(
        raw_info,
        trans=trans,
        src=src_fif,
        bem=bem_fif,
        meg=(data_type == "meg"),
        eeg=(data_type == "eeg"),
        verbose=verbose,
    )
    src = fwd["src"]

    tstep = 1.0 / raw_info["sfreq"]
    n_samples = int(duration * raw_info["sfreq"])
    t = np.arange(n_samples) * tstep

    amp_scale = _MEG_AMPLITUDE_SCALE if data_type == "meg" else _EEG_AMPLITUDE_SCALE
    source_time_series = np.sin(2.0 * np.pi * frequency * t) * amp_scale * amplitude

    # Pick a single central vertex in the target label
    selected_label = mne.read_labels_from_annot(
        subject, regexp=brain_label, subjects_dir=subjects_dir, verbose=verbose
    )[0]
    label = select_sources(
        subject,
        selected_label,
        location="center",
        extent=1,
        grow_outside=True,
        subjects_dir=subjects_dir,
    )

    # Build events: one onset per epoch, separated by gap_duration samples
    gap_samples = int(gap_duration * raw_info["sfreq"])
    start_samples = int(start * raw_info["sfreq"])
    events = np.zeros((n_repetition, 3), dtype=int)
    events[:, 0] = start_samples + gap_samples * np.arange(n_repetition)
    events[:, 2] = 1

    source_sim = SourceSimulator(src, tstep=tstep)
    source_sim.add_data(label, source_time_series, events)

    # Project to sensors and add noise
    raw = _mne_simulate_raw(raw_info, source_sim, forward=fwd, verbose=verbose)
    cov = mne.make_ad_hoc_cov(raw.info, verbose=verbose)
    with warnings.catch_warnings():
        # The ad hoc covariance is diagonal, so the average reference it asks
        # for makes no difference to the noise.
        warnings.filterwarnings("ignore", message="No average EEG reference present")
        add_noise(
            raw,
            cov,
            iir_filter=None if iir_filter is None else list(iir_filter),
            verbose=verbose,
            **seeds[0],
        )
    if add_eog_artifacts:
        add_eog(raw, verbose=verbose, **seeds[1])
    return raw


def simulate_nf_session(
    *,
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
    rng=None,
    verbose: Union[bool, str, int, None] = None,
) -> tuple:
    """Simulate EEG for testing a neurofeedback session, with its artifacts.

    Produces synthetic EEG with:

    * **1/f background noise** (pink noise) on all channels
    * **Alpha-band oscillations** with realistic spatial topography
      (occipital channels have strongest alpha)
    * **Alpha reactivity**: alpha power is reduced during simulated NF
      "active" epochs (mimics ERD during cognitive effort)
    * **Eye-blink artefacts** at realistic rate (≈15/min) with frontal
      topography
    * **Muscle noise bursts** as short high-frequency transients
    * **Slow electrode drift** (low-frequency random walk)

    .. versionadded:: 1.4.0
       It was ``mne_rt.tools.simulate_nf_session``, whose ``rng_seed`` is now
       ``rng``, as MNE names it.

    Parameters
    ----------
    duration : float, default 120.0
        Total recording duration in seconds.
    sfreq : float, default 256.0
        Sampling rate in Hz.
    n_channels : {32, 64, 128, 256}, default 64
        Number of EEG channels, laid out by the ``biosemi`` montage of that size.
    alpha_frange : tuple, default (8.0, 13.0)
        Alpha-band frequency range (Hz).
    alpha_amplitude : float, default 15e-6
        Peak alpha oscillation amplitude at occipital electrodes (V).
    background_amplitude : float, default 5e-6
        Broadband 1/f noise amplitude (V).
    n_blinks : int, default 15
        Number of blink artefacts to inject.
    blink_amplitude : float, default 150e-6
        Peak blink amplitude (V) at Fp1/Fp2.
    muscle_rate : float, default 0.05
        Fraction of windows contaminated with muscle bursts (0–1).
    muscle_amplitude : float, default 30e-6
        Peak muscle burst amplitude (V).
    drift_amplitude : float, default 20e-6
        Peak slow-drift amplitude (V).
    alpha_reactivity : bool, default True
        If True, alpha power is reduced by ~50% during NF epochs.
    nf_epoch_fraction : float, default 0.5
        Fraction of total duration where NF-state (reduced alpha) applies.
    rng : None | int | instance of ~numpy.random.Generator, default None
        Seeds everything random in the recording; ``None`` takes fresh entropy.
    verbose : bool | str | int | None, default None
        Control verbosity of the logging output. If ``None``, use the
        default verbosity level. See :func:`~mne_rt.set_log_level`.

    Returns
    -------
    raw : mne.io.RawArray
        Simulated raw EEG.
    nf_state : ndarray, shape (n_samples,)
        Boolean mask: True where simulated NF-state (reduced alpha) is active.

    Notes
    -----
    The function uses a standard biosemi64 montage channel layout. Channels
    are sorted into occipital (O1, Oz, O2, POz, PO3, PO4, PO7, PO8),
    frontal (Fp1, Fp2, AF7, AF8), and remaining groups to assign
    spatially realistic source weights.

    References
    ----------
    Niedermeyer, E., & da Silva, F. L. (2005). Electroencephalography:
    Basic Principles, Clinical Applications, and Related Fields. LWW.

    Pfurtscheller, G., & Aranibar, A. (1977). Event-related cortical
    desynchronisation detected by power measurements of scalp EEG.
    Electroencephalography and clinical Neurophysiology, 42(6), 817–826.

    Examples
    --------
    A minute of EEG with blinks, muscle and drift, its alpha lower half the
    time, streamed into a session:

    >>> raw, nf_state = simulate_nf_session(duration=60.0, rng=0)
    >>> nf.connect_to_array(raw.get_data(), raw.info, n_repeat=np.inf)
    """
    from scipy.signal import butter, sosfiltfilt

    rng = np.random.default_rng(rng)

    n_samples = int(duration * sfreq)
    info = _make_sensor_info("eeg", sfreq, n_channels)
    ch_names = info["ch_names"]

    # Spatial weight vectors
    occipital_names = _nearest_channels(info, ["O1", "Oz", "O2", "POz", "PO3", "PO4", "PO7", "PO8"])
    frontal_names = _nearest_channels(info, ["Fp1", "Fp2", "AF7", "AF8"])

    alpha_weights = np.zeros(n_channels)
    blink_weights = np.zeros(n_channels)
    for i, ch in enumerate(ch_names):
        if ch in occipital_names:
            alpha_weights[i] = 1.0
        elif ch in frontal_names:
            alpha_weights[i] = 0.1
            blink_weights[i] = 1.0
        else:
            alpha_weights[i] = 0.3
            blink_weights[i] = 0.05

    # Normalise weights so they sum to 1 (max-normalise for spatial realism)
    if alpha_weights.max() > 0:
        alpha_weights /= alpha_weights.max()
    if blink_weights.max() > 0:
        blink_weights /= blink_weights.max()

    # NF state mask (consecutive block in the middle of the recording)
    nf_state = np.zeros(n_samples, dtype=bool)
    nf_n = int(nf_epoch_fraction * n_samples)
    nf_start = (n_samples - nf_n) // 2
    nf_state[nf_start : nf_start + nf_n] = True

    # 1. Pink noise (all channels)
    def _pink_noise(n: int) -> np.ndarray:
        white = rng.standard_normal(n)
        fft_vals = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n)
        # Avoid division by zero at DC; set DC to 0.
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(freqs == 0, 0.0, 1.0 / np.sqrt(freqs))
        fft_vals *= scale
        pink = np.fft.irfft(fft_vals, n=n)
        rms = np.sqrt(np.mean(pink**2))
        return pink / (rms + 1e-30)

    data = np.zeros((n_channels, n_samples))
    for c in range(n_channels):
        data[c] = _pink_noise(n_samples) * background_amplitude

    # 2. Alpha oscillations
    iaf = (alpha_frange[0] + alpha_frange[1]) / 2.0  # individual alpha frequency
    t = np.arange(n_samples) / sfreq
    # Random phase offset per channel to avoid perfectly synchronous oscillations
    phase_offsets = rng.uniform(0, 2 * np.pi, n_channels)

    for c in range(n_channels):
        alpha_signal = np.sin(2.0 * np.pi * iaf * t + phase_offsets[c])
        if alpha_reactivity:
            # Reduce alpha amplitude by 50% during NF state
            amplitude_mod = np.where(nf_state, 0.5, 1.0)
            alpha_signal = alpha_signal * amplitude_mod
        data[c] += alpha_weights[c] * alpha_amplitude * alpha_signal

    # 3. Eye blink artefacts
    if n_blinks > 0:
        blink_duration_s = 0.2  # 200 ms Gaussian envelope
        blink_sigma_samples = int(blink_duration_s / 2 * sfreq)
        blink_half_width = 3 * blink_sigma_samples
        blink_t = np.arange(-blink_half_width, blink_half_width + 1)
        blink_template = np.exp(-(blink_t**2) / (2 * blink_sigma_samples**2))

        blink_times = rng.integers(blink_half_width, n_samples - blink_half_width, size=n_blinks)
        for bt in blink_times:
            start = bt - blink_half_width
            end = bt + blink_half_width + 1
            actual_len = min(end, n_samples) - max(start, 0)
            tmpl_start = max(0, -start)
            tmpl_end = tmpl_start + actual_len
            data_start = max(0, start)
            for c in range(n_channels):
                data[c, data_start : data_start + actual_len] += (
                    blink_weights[c] * blink_amplitude * blink_template[tmpl_start:tmpl_end]
                )

    # 4. Muscle bursts
    window_size = int(sfreq)  # 1-second windows
    n_windows = n_samples // window_size
    n_muscle_windows = int(muscle_rate * n_windows)
    muscle_window_indices = rng.choice(n_windows, size=n_muscle_windows, replace=False)

    for wi in muscle_window_indices:
        ws = wi * window_size
        we = ws + window_size
        # Band-limited high-frequency noise (30–150 Hz)
        burst = rng.standard_normal((n_channels, window_size))
        sos = butter(
            4,
            [30.0 / (sfreq / 2), min(150.0, sfreq / 2 - 1) / (sfreq / 2)],
            btype="bandpass",
            output="sos",
        )
        for c in range(n_channels):
            burst[c] = sosfiltfilt(sos, burst[c])
        rms_burst = np.sqrt(np.mean(burst**2, axis=1, keepdims=True))
        burst /= rms_burst + 1e-30
        data[:, ws:we] += muscle_amplitude * burst

    # 5. Slow electrode drift
    drift_raw = rng.standard_normal((n_channels, n_samples))
    sos_drift = butter(
        2,
        0.5 / (sfreq / 2),
        btype="low",
        output="sos",
    )
    for c in range(n_channels):
        drift_filtered = sosfiltfilt(sos_drift, drift_raw[c])
        max_drift = np.abs(drift_filtered).max()
        if max_drift > 0:
            drift_filtered /= max_drift
        data[c] += drift_amplitude * drift_filtered

    raw = mne.io.RawArray(data, info, verbose=verbose)
    return raw, nf_state


# Internal helpers


def _rng_kw(func, seed: int) -> dict:
    """``seed`` as ``func``'s keyword: ``rng`` from MNE 1.13, ``random_state`` before."""
    return {"rng" if "rng" in inspect.signature(func).parameters else "random_state": seed}


def _nearest_channels(info: mne.Info, names: list) -> set:
    """The channels of ``info`` at the 10-20 positions ``names``.

    Montages that use 10-20 names (biosemi32 and 64) are matched by name;
    biosemi128 and 256 name their channels A1, B1, ..., so the channel closest
    to each position in biosemi64 is taken instead.
    """
    present = set(names) & set(info["ch_names"])
    if present:
        return present
    ref = mne.channels.make_standard_montage("biosemi64").get_positions()["ch_pos"]
    pos = info.get_montage().get_positions()["ch_pos"]
    ch = list(pos)
    xyz = np.array([pos[c] for c in ch])
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    out = set()
    for name in names:
        r = ref[name] / np.linalg.norm(ref[name])
        out.add(ch[int(np.argmax(xyz @ r))])
    return out


def _make_sensor_info(data_type: str, sfreq: float, n_eeg_channels: int) -> mne.Info:
    """Build an :class:`mne.Info` object for the requested modality.

    For EEG a standard montage is used; for MEG the MNE sample dataset
    Vectorview info is used as template (magnetometers + gradiometers).
    """
    if data_type == "meg":
        try:
            sample_dir = mne.datasets.sample.data_path(verbose=False)
        except Exception as exc:
            raise RuntimeError(
                "MEG simulation requires the MNE sample dataset. "
                "Install it with: mne.datasets.sample.data_path()"
            ) from exc
        raw_fname = os.path.join(sample_dir, "MEG", "sample", "sample_audvis_raw.fif")
        info = mne.io.read_info(raw_fname, verbose=False)
        # Keep only MEG channels; resample info sfreq if different
        meg_picks = mne.pick_types(info, meg=True, eeg=False, stim=False, exclude="bads")
        info = mne.pick_info(info, sel=meg_picks)
        info["sfreq"] = float(sfreq)
        return info

    # EEG — use a standard biosemi/easycap montage
    if n_eeg_channels not in (32, 64, 128, 256):
        raise ValueError(
            f"n_eeg_channels must be 32, 64, 128 or 256 (a biosemi montage), not {n_eeg_channels}."
        )
    montage = mne.channels.make_standard_montage(f"biosemi{n_eeg_channels}")
    info = mne.create_info(
        ch_names=montage.ch_names,
        sfreq=float(sfreq),
        ch_types="eeg",
    )
    info.set_montage(montage)
    return info
