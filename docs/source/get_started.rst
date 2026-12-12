.. _get-started:

Get started
===========

From installing MNE-RT to a first neurofeedback session and its results, in
five steps. No amplifier is needed: a recording played back over LSL stands in
for one.

1. Install
----------

.. code-block:: bash

    pip install "mne-rt[pyqt6]"

The ``pyqt6`` extra brings the live windows. conda, uv and the other extras
are in :doc:`install`.

2. See a session run
--------------------

.. code-block:: bash

    mne-rt demo

This plays a bundled recording as if it came from an amplifier and runs a
session on it, with the neurofeedback trace and the raw signal in their live
windows. ``mne-rt demo --help`` lists what it can change: the modality, the
protocol, the duration, the viewers.

3. Run your own session
-----------------------

The same session from Python, where every step can be changed:

.. code-block:: python

    from mne_rt import RTStream
    from mne_rt.protocols import ZScoreProtocol

    nf = RTStream(
        "01",                          # the participant
        session="01",
        subjects_dir="nf_data",        # where everything is saved
        montage="easycap-M1",
        bandpass_freq=(1.0, 40.0),     # applied to the stream as it arrives
        notch_freq=50.0,
    )
    nf.connect_to_lsl(mock_lsl=True)   # an amplifier: stream_name="MyAmp"
    nf.record_baseline(baseline_duration=60)
    nf.find_bad_channels()             # leaves them out of the session
    nf.record_main(
        duration=300,
        modality="sensor_power",       # alpha power, 8 to 13 Hz
        protocol=ZScoreProtocol(direction="up", zscore_threshold=0.5),
    )

The **baseline** is a minute of rest that the session is compared against.
In the **session**, every half second, the alpha power of the last second is
computed and rewarded when it is half a standard deviation above its running
mean. With an amplifier, leave out ``mock_lsl`` and give its LSL stream's name.

4. Find the results
-------------------

Everything is saved under ``subjects_dir``, in BIDS-like folders:

.. code-block:: text

    nf_data/sub-01/ses-01/
    ├── eeg/sub-01_ses-01_task-baseline_eeg.fif
    └── beh/sub-01_ses-01_task-neurofeedback_beh.json
        beh/sub-01_ses-01_task-neurofeedback_beh.tsv

``eeg/`` holds the baseline; ``beh/`` holds each window's values, rewards and
the session's settings, as JSON and as a table. To look at them, load the
session back, or make its report, an HTML page with the spectra, the feedback
and the signal's quality:

.. code-block:: python

    fname = nf.subject_dir / "beh" / "sub-01_ses-01_task-neurofeedback_beh.json"
    session = RTStream.load_nf_data(fname)
    nf.create_report(open_browser=True)

5. Go further
-------------

- :ref:`tut-first-session` runs this session step by step and plots it;
  :ref:`tut-after-session` covers several blocks, quality checks and a second
  session.
- The :doc:`tutorials <auto_tutorials/index>` explain the
  :doc:`features <auto_tutorials/features/index>`, the
  :doc:`protocols <auto_tutorials/protocols/index>`,
  :doc:`artifact correction <auto_tutorials/artifacts/index>` and
  :doc:`decoding <auto_tutorials/decoding/index>`, each on simulated data.
- The :doc:`examples <auto_examples/index>` are complete sessions to adapt.
- :doc:`cli` runs a whole session from the command line, without writing Python.
