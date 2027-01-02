"""
A modality of your own
======================

When the feature you want to train is not one of the built-in modalities,
write it as a :class:`~mne_rt.Modality` and give it to
:meth:`~mne_rt.RTStream.record_main`. This example tracks the aperiodic
exponent, the slope of the spectrum's 1/f background, which steepens with
sleepiness and anaesthesia and flattens with age.
"""

# %%
# A stream whose background changes
# ---------------------------------
# The stream has no rhythm, only a 1/f background: its exponent is 1 for the
# first 15 s and 2 for the next 15 s.

import tempfile

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne_lsl.lsl import local_clock

from mne_rt import Modality, RTStream

sfreq = 256.0
ch_names = ["F3", "F4", "C3", "C4", "P3", "P4", "Cz", "Pz"]
info = mne.create_info(ch_names, sfreq, ch_types="eeg")
info.set_montage("easycap-M1")

rng = np.random.default_rng(3)
n = int(30 * sfreq)
freqs = np.fft.rfftfreq(n, 1 / sfreq)


def background(exponent):
    """Noise whose power falls as 1 / f ** exponent."""
    spectrum = rng.standard_normal((len(ch_names), freqs.size)) * 1j
    spectrum += rng.standard_normal((len(ch_names), freqs.size))
    spectrum[:, 1:] *= freqs[1:] ** (-exponent / 2)
    spectrum[:, 0] = 0
    x = np.fft.irfft(spectrum, n)
    return x / x.std(axis=1, keepdims=True)


true_exponent = np.where(np.arange(n) < n // 2, 1.0, 2.0)
data = 10e-6 * np.where(true_exponent == 1.0, background(1.0), background(2.0))

# %%
# The modality
# ------------
# A modality is a class with a ``name``, its parameters in ``__init__`` (each
# with a default), a :meth:`~mne_rt.Modality.prepare` run once before the
# session, and a call that turns one window into one value. What does not
# change between windows (the channels' rows, the frequencies, the taper) is
# computed in ``prepare``, so each window costs one FFT and one line fit.
# ``prepare`` is also where a setup that cannot work is refused: here, a
# channel the session does not have, or a window too short to resolve the
# band.


class AperiodicExponent(Modality):
    """The exponent of a line fitted to the log spectrum over ``frange``."""

    name = "aperiodic_exponent"

    def __init__(self, channels=("Cz",), frange=(2.0, 40.0)):
        self.channels = list(channels)
        self.frange = frange

    def prepare(self, ctx):
        names = ctx.info["ch_names"]  # the window's rows, bad channels left out
        missing = [ch for ch in self.channels if ch not in names]
        if missing:
            raise ValueError(f"The session has no channels {missing}.")
        self._rows = [names.index(ch) for ch in self.channels]
        f = np.fft.rfftfreq(ctx.n_times, 1 / ctx.sfreq)
        band = (f >= self.frange[0]) & (f <= self.frange[1])
        if band.sum() < 10:
            raise ValueError(f"{ctx.n_times} samples are too few to fit {self.frange} Hz.")
        self._band = band
        self._log_f = np.log10(f[band])
        self._taper = np.hanning(ctx.n_times)

    def __call__(self, window):
        spectrum = np.abs(np.fft.rfft(window[self._rows] * self._taper)) ** 2
        log_power = np.log10(spectrum[:, self._band].mean(axis=0))
        slope = np.polyfit(self._log_f, log_power, 1)[0]
        return -slope


# %%
# The session
# -----------
# The instance is given to ``modality=`` as a name would be. Its values are
# smoothed, judged by a protocol, sent, shown and saved under its ``name``, as
# a built-in modality's are.

nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=tempfile.mkdtemp(prefix="mne_rt_example_"),
    montage="easycap-M1",
    data_type="eeg",
    verbose=False,
)
t_start = local_clock()
nf.connect_to_array(data, info, n_repeat=np.inf, verbose=False)
nf.record_main(
    duration=30,
    modality=AperiodicExponent(channels=["C3", "C4", "Cz", "P3", "P4", "Pz"]),
    winsize=2.0,
    signal_smoothing=1.0,
    viewers=[],
    save=(),
    verbose=False,
)

# %%
# What it tracked
# ---------------
# Each value is plotted at its window's place in the stream, against the
# exponent the stream was made with. The window at 15 s holds both halves; a
# window running past the stream's end, where it starts over, is left out.

onsets = np.asarray(nf.window_onsets)
start = (onsets - t_start) % (n / sfreq)
ok = np.isfinite(onsets) & (start <= n / sfreq - 2.0)
centre = start[ok] + 1.0
values = np.asarray(nf.nf_data["aperiodic_exponent"])[ok]

fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
ax.plot([0, 15, 15, 30], [1, 1, 2, 2], color="0.6", lw=1.2, label="the stream's")
ax.plot(centre, values, "o", color="#2F6F8F", ms=5, label="live estimate")
ax.set(xlabel="Time in the stream (s)", ylabel="Aperiodic exponent", ylim=(0, 3))
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper left")

for exponent in (1.0, 2.0):
    sel = (centre < 14) if exponent == 1.0 else (centre > 16)
    print(f"exponent {exponent:.0f}: estimated {values[sel].mean():.2f} ± {values[sel].std():.2f}")

# %%
# Selecting it by name
# --------------------
# :func:`~mne_rt.register_modality` makes the class selectable by its name, so
# that ``modality_params`` sets its parameters and several instances of it run
# side by side, as for the built-in modalities::
#
#     from mne_rt import register_modality
#
#     register_modality(AperiodicExponent)
#     nf.record_main(
#         duration=60,
#         modality=["aperiodic_exponent@frontal", "aperiodic_exponent@parietal"],
#         modality_params={
#             "aperiodic_exponent@frontal": {"channels": ["F3", "F4"]},
#             "aperiodic_exponent@parietal": {"channels": ["P3", "P4"]},
#         },
#     )
#
# A built-in modality's parameters and formula are on its class's page, all
# listed under :ref:`modalities <modalities>`.
