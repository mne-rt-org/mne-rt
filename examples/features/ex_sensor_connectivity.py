"""
Sensor connectivity between two channels
========================================

Track alpha coherence between C3 and C4 while data streams in.
The mock stream shares an alpha rhythm between the two channels,
so their coherence should be clearly above chance.
"""

import matplotlib.pyplot as plt
import mne
import numpy as np

from mne_rt import RTStream

# %%
# Make a mock stream with a shared alpha rhythm
# ----------------------------------------------
# C3 and C4 get the same 10 Hz oscillation on top of independent
# noise; the other channels are noise only.

rng = np.random.default_rng(42)
ch_names = ["F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]
sfreq = 250.0
times = np.arange(0, 30, 1 / sfreq)
shared_alpha = np.sin(2 * np.pi * 10 * times)

data = rng.standard_normal((len(ch_names), len(times))) * 5e-6
data[ch_names.index("C3")] += 10e-6 * shared_alpha
data[ch_names.index("C4")] += 10e-6 * np.roll(shared_alpha, 3)

info = mne.create_info(ch_names, sfreq, "eeg")
info.set_montage(mne.channels.make_standard_montage("easycap-M1"))

# %%
# Record alpha coherence in real time
# -----------------------------------
# ``channels`` takes the pairs to connect, here just C3-C4.
# ``frange`` limits the estimate to the alpha band.

stream = RTStream(info=info)
stream.connect_to_array(data, info, n_repeat=np.inf)
stream.record_main(
    modality="sensor_connectivity",
    modality_params={
        "channels": [["C3", "C4"]],
        "method": "coh",
        "frange": [8, 13],
    },
    duration=10,
    save=False,
    show=False,
    ci=0.1,
)

# %%
# Look at the recorded coherence
# ------------------------------

times_out, values = stream.feature_history()
print(f"Mean C3-C4 alpha coherence: {np.mean(values):.2f}")

fig, ax = plt.subplots()
ax.plot(times_out, values)
ax.set(xlabel="Time (s)", ylabel="Coherence", ylim=(0, 1))
ax.set_title("C3-C4 alpha coherence")
plt.show()
