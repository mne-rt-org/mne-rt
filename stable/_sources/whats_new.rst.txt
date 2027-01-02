.. _whats_new:

What's new
==========

.. _changes_1_4_0:

Version 1.4.0
--------------

*2027-01-02*

Enhancements
^^^^^^^^^^^^

- :ref:`design` and :ref:`citing` pages under Documentation: the rules MNE-RT is built by, and how to cite it.
- A :ref:`how-a-session-runs` page: what is prepared before the session, what each window goes through and in
  which order, the clocks, the end of a run, and what is refused rather than approximated.
- The spectral modalities take a ``method_kw``, as MNE's ``compute_psd(method_kw=)``: the options of their spectral
  estimate (Welch's ``nperseg``, multitaper's ``bandwidth``, …), refused before the session when the method does not
  take them; :class:`~mne_rt.modalities.Entropy` takes its spectral estimate's as ``psd_method_kw``. Welch on a window
  shorter than 256 samples no longer warns on every window.
- :class:`~mne_rt.modalities.SpectralCentroid` takes a ``method`` and ``method_kw`` (the untapered FFT by default),
  :class:`~mne_rt.modalities.IndividualPeakPower` estimates its windows with its ``method`` too (they were always
  Welch, so ``method="multitaper"`` now changes them), and the
  connectivity modalities take a ``method_kw`` for :func:`mne_connectivity.spectral_connectivity_time`, checked before
  the session.
- All modalities are classes, such as :class:`~mne_rt.modalities.SensorPower`, that ``modality=`` also takes. A
  band too narrow for the window's spectrum, an unknown ``entropy`` method or ``scp`` reference are refused before
  the session, instead of at its first window or, for ``scp``, not at all.
- Each modality's formula, parameters and references are on its class's page, which replaces the Real-time Feature
  Modalities page.
- The :ref:`API reference <api>` has a page per part of a session, as MNE-Python's, each listed with its classes in the
  section navigation; links to the old page's sections still lead to them.
- The :ref:`decoding` page explains what a decoder computes (common spatial patterns, with its formula), how it is
  calibrated and validated, and what its probability becomes in a session.
- The API pages list what a class inherits from an MNE-RT base (the modalities' :meth:`~mne_rt.Modality.fork`,
  :class:`~mne_rt.viz.EvokedBrainPlot`'s methods), and their example tiles show a one-line hint.
- A :ref:`documentation` page, as MNE-Python's, gathers the tutorials, the examples and the guides (visualisation,
  protocols, artifact correction, decoding, latency, the command line) and a :ref:`glossary`; the navbar is Installation,
  Documentation, API Reference and What's new.
- Write your own neurofeedback feature as a :class:`~mne_rt.Modality` and give it to
  :meth:`~mne_rt.RTStream.record_main` beside the built-in modalities, or register it with
  :func:`~mne_rt.register_modality` to select it by name; see the
  :ref:`example <sphx_glr_auto_examples_features_ex_custom_modality.py>`.
- :meth:`~mne_rt.RTStream.record_main` takes one protocol per condition (``protocol={"scp": {"negativity": ...,
  "positivity": ...}}``), and ``scp`` with ``baseline="trial"`` gives each window's shift from the trial's start, for
  SCP training; see the :ref:`SCP training example <sphx_glr_auto_examples_neurofeedback_ex_scp_training.py>`.
- :class:`~mne_rt.viz.RunComparison` shows each run's block averages and its regulation effect (task minus rest, as
  Cohen's d) over the runs with its slope, marks transfer runs, and can show each run as its change from its baseline.
- :class:`~mne_rt.viz.RunComparison` can overlay the runs on one plot, align them on their first block of a condition,
  open every run of a subject (:meth:`~mne_rt.viz.RunComparison.from_subject`), and save its figure and table.
- :meth:`~mne_rt.RTStream.create_report` adds the subject's neurofeedback runs so far, each run's reward rate and
  regulation effect with their slope over the runs, when there are earlier runs (``include_runs=False`` leaves it out).
- A session saves each feature's mean and SD on the baseline, the reference
  :class:`~mne_rt.viz.RunComparison` compares runs on different days with.
- :class:`~mne_rt.SessionMonitor` (``outputs=[SessionMonitor(8765)]``, ``mne-rt run --monitor 8765``) serves a
  session's state read-only over HTTP, and a page that shows it in a browser, for an operator outside the
  shielded room; it needs no new dependency.
- :class:`~mne_rt.viz.RunComparison` (``mne-rt replay run-01_beh.json run-02_beh.json ...``) stacks several saved runs
  on one time axis, with each run's reward rate overall and in each condition.
- :class:`~mne_rt.viz.SessionReplay` exports a clip of the session as an MP4 or a GIF
  (:meth:`~mne_rt.viz.SessionReplay.export`, *Export clip*, ``mne-rt replay --export``).
- :class:`~mne_rt.preprocessing.AdaptiveMultibandGEDAIDenoiser` is about 3x faster per chunk on 64 channels
  with ``broadband_pass=False`` (5-6x with ``refit=False``), using buffered BLAS/FFT FIR filtering,
  precomputed Cholesky whitening, and an incremental ring-buffer covariance update.
- :class:`~mne_rt.viz.TopomapPlot` builds each map's interpolation once and redraws only the maps: 23 ms a frame
  instead of 45.
- The viewers draw their grid behind the data instead of in their axes, which no longer repaint with each frame:
  :class:`~mne_rt.viz.NFPlot` takes 12 ms a frame instead of 28 on a HiDPI screen, RawPlot 8 instead of 12.
- The :ref:`latency` page times each artifact correction and each viewer's frame (``benchmarks/latency.py --viewers``).
- :class:`~mne_rt.viz.SessionReplay` shows the values sent to the participant's display, as bars against their
  thresholds, and takes debrief notes (:meth:`~mne_rt.viz.SessionReplay.add_note`), saved in the session's file.
- :class:`~mne_rt.viz.RawPlot` draws all 306 MEG channels at 1 to 4 kHz in about a frame (30 ms), and a page of 20 in
  4 ms; it and :class:`~mne_rt.viz.PSDPlot` report their frame time (``frame_ms``) and say in the log when they cannot keep up.
- :class:`~mne_rt.viz.SessionReplay` (``mne-rt replay``) scrubs or plays through a saved session: its
  raw signal, features with the threshold each window was judged against, rewards, markers,
  operator events and signal quality, in step; *Analyse window* shows the window under the
  cursor's spectrum against the baseline's, and its topomap.
- The session JSON records the stream's band-pass and notch, and whether the baseline was
  recorded through them (``bandpass_hz``, ``notch_hz``, ``baseline_filtered``).
- The session JSON marks each window over the artifact limit (``windows["artifact"]``).
- :class:`~mne_rt.viz.NFPlot` shows the session's history under the traces: the reward rate over the last
  30 s and since the start, the threshold, and this run's reward rate beside earlier runs'
  (:attr:`RTStream.run_history <mne_rt.RTStream.run_history>`).
- :class:`~mne_rt.viz.SpectrogramPlot` shows power over time and frequency, scrolling, in dB or as the
  change from the baseline's (``viewers=[..., "spectrogram"]``, ``mne-rt run --spectrogram``).
- :class:`~mne_rt.viz.OperatorPanel` is the experimenter's window during a session: its state, each
  channel's signal quality, and controls to pause the feedback, mark events, add notes and end it
  (``viewers=[..., "operator"]``, ``mne-rt run --operator``); paused windows get a ``paused`` column.
- :class:`~mne_rt.viz.PSDPlot` shows each window's power spectrum over the baseline's, averaged
  and for each channel clicked on a scalp map, with the range, band and smoothing set live and each peak read out (``viewers=[..., "psd"]``, ``mne-rt run --psd``).
- ``record_main(estimate_delays=True)`` measures each window's end-to-end latency in
  :attr:`~mne_rt.RTStream.latencies`, and ``benchmarks/latency.py`` measures the whole
  loop; see :ref:`latency`.
- The session report draws markers, windows withheld, rejected or over the artifact
  limit, each feature with its rewards, and SNR on one timeline, each window at its end.
- ``mne-rt run`` takes markers (``--marker-stream``, ``--mock-markers``, ``--marker-id``),
  ``--gate``, and ``--calibrate`` to fit and check a decoder before a decode session.
- :meth:`~mne_rt.RTStream.connect_mock_markers` uses a replayed recording's annotations
  as the session's markers (bad spans left out), so windows are labelled and calibration
  epochs cut by them.
- **Calibrating a decoder in the session.** :meth:`~mne_rt.RTStream.record_calibration`
  cuts a cued run into labelled epochs and :meth:`~mne_rt.RTStream.fit_decoder` fits,
  cross-validates and attaches a decoder; :func:`mne_rt.viz.check_decoder` shows the
  result with buttons to start feedback or calibrate again.
- **Bad channels and windows in a session.** :meth:`~mne_rt.RTStream.find_bad_channels`
  leaves channels found bad on the baseline out of the session (it warns without a
  band-pass, where drift and line noise can make a channel look bad), and ``record_main``'s
  ``track`` takes ``"bad_windows"`` (windows outside a Riemannian potato get no
  feedback and are saved as ``n/a``) and ``"bad_channels"`` (channels going bad are
  reported). Missing values are now written as ``null`` in the JSON and ``n/a`` in
  the TSV.
- **Each condition's evoked response on the brain.**
  :class:`~mne_rt.viz.EvokedBrainPlot` draws each condition's average from
  :class:`~mne_rt.RTEpochs` through an inverse operator, exactly as
  :func:`mne.minimum_norm.apply_inverse` would, at a time of the epoch chosen
  with a slider, played through, or at its peak. ``mne-rt demo-erp --brain``
  opens it on the sample subject.
- **Parcels on the brain.** :class:`~mne_rt.viz.BrainPlot` draws Desikan-Killiany
  or Destrieux borders smoothly on any surface, and a click on a parcel follows
  its value over time in a strip below the brain
  (:meth:`~mne_rt.viz.BrainPlot.set_parcellation`,
  :meth:`~mne_rt.viz.BrainPlot.select_parcel`).
- :class:`~mne_rt.viz.BrainPlot` and :class:`~mne_rt.viz.EvokedBrainPlot` have
  an Unfold slider, from the folded cortex to the inflated one and on to a flat
  map, also ``"flat"`` in the surface menu, on the ``f`` key and for ``--surf``.
  :meth:`~mne_rt.viz.BrainPlot.set_unfold` sets it from code.
- **Bad epochs are left out.** An epoch marked bad in
  :class:`~mne_rt.viz.EpochPlot` is left out of
  :meth:`~mne_rt.RTEpochs.get_evoked`, the ERP viewers' averages and
  :meth:`~mne_rt.RTEpochs.get_trials`, and dropped from
  :meth:`~mne_rt.RTEpochs.get_epochs` as ``"USER"``; Ctrl+Z or ⌘Z undoes a mark.
- With a ``combiner``, :class:`~mne_rt.viz.NFPlot`'s combined row shows each
  modality's part of the feedback, given by the new
  :meth:`FeatureCombiner.contributions() <mne_rt.combiners.FeatureCombiner.contributions>`.
- The live viewers share one look: the same axes, fonts and side panels, from
  one theme and one stylesheet.
- The viewers reopen where they were last closed, at the same size;
  :func:`mne_rt.viz.forget_window_positions` forgets those places.
- Each window is saved with the threshold it was judged against
  (``threshold_<modality>``), from the protocols' new ``judged_threshold``; NFPlot's
  history strip and the report draw it as it moved.

Bug fixes
^^^^^^^^^

- :class:`~mne_rt.combiners.WeightedSumCombiner` divides by the sum of the weights' absolute values: weights summing to
  zero gave 0.0 with a wrong warning, and weights summing below zero flipped the combined value's sign. Values change
  for weights of both signs.
- A function given ``verbose=`` puts MNE's log level back after the call, as it does MNE-RT's; it used to leave MNE at
  that level for the rest of the process.
- A window where a modality has no value (``nan``) is recorded as one and left out of the smoothing, the z-score, the
  protocol and the combiner; it used to make every later value of that modality ``nan`` for the rest of the run.
- :meth:`~mne_rt.RTStream.create_report` escapes condition names and the other text it puts in its tables, so a name with ``<`` or ``&`` no longer breaks the page.
- ORICA and single-band GEDAI blink templates now work on a plain install: ``onnxruntime`` is a core
  dependency, and :func:`~mne_rt.tools.create_blink_template` checks for an ICLabel backend before
  fitting ICA, failing fast with install instructions if none is present.
- ``gate_conditions`` given as marker codes (``[1]``) muted the whole run: windows carry their code as a string. A code now matches, and
  a name that no window can carry (without a ``marker_id`` map) is refused before the run, as a misspelt one already was.
- A window that fails after its protocols judged it is now undone in them too, as it already was in the saved data:
  the report's thresholds and a protocol reused in the next block no longer count it. A custom protocol keeps it, with a warning.
- Adaptive z-scoring (``normalize`` with ``alpha > 0``) overestimated the input variance by ``2/(2-alpha)``
  and, by scoring a window after folding it in, could never pass ``|z| = (1-alpha)/sqrt(alpha)`` (2.85 at
  ``alpha=0.1``). Each window is now scored first, then folded in with a discounted Welford update.
- :func:`~mne_rt.tools.compute_bandpower` sums the spectrum's bins instead of integrating them with Simpson's rule, which gave a band
  holding one bin no power and relative powers above 1 (``sensor_power``, ``band_ratio`` and the others built on it). Absolute values change slightly.
- :func:`~mne_rt.tools.compute_bandpower` gives the same absolute power with every method, the signal's variance over the
  whole spectrum: ``fft`` gave half of it and ``multitaper`` ``sfreq`` times it, which changed absolute ``sensor_power``.
- :meth:`~mne_rt.RTStream.record_main` no longer passes
  :class:`~mne_rt.ZScoredNormCombiner` warmup placeholder zeros
  (or ``0.0`` fallbacks from a failing ``combine()``) to the combined
  protocol; evaluation now starts with the first computed value and still
  runs for a genuine ``0.0`` after warmup.
- A rewarded window whose reward magnitude was 0 (a protocol's first window, say) was read as not rewarded in the saved files, the session replay, the run comparison, the report and the operator panel.
  Sessions now save whether each window was rewarded, as ``rewarded_<modality>`` (n/a where the protocol did not judge it) and ``nf.rewarded_data``.
- :class:`~mne_rt.protocols.TransferProtocol` weights each new sample by ``adapt_rate`` consistently in
  its mean and variance, so a small positive ``adapt_rate`` no longer shrinks the variance and inflates
  z-scores.
- ``connect_to_lsl(mock_lsl=True)`` and :meth:`~mne_rt.RTStream.connect_mock_markers` no longer time out at random:
  they look the player's streams up by name alone, and give up an opening that hangs for a new one.
- :meth:`~mne_rt.RTStream.record_baseline` called right after connecting no longer saves seconds of zeros from the
  stream's empty buffer, which lowered everything fitted on the baseline. It and
  :meth:`~mne_rt.RTStream.record_calibration` keep each sample that arrives after the call once, and say what they missed.
- :class:`~mne_rt.viz.TopomapPlot`'s maps no longer depend on the data's units: at EEG band powers MNE's interpolation
  stopped early and drew them a few percent off.
- The operator panel's End button no longer reads "Click again to end" once the session has ended.
- NFPlot's history strip showed an adaptive protocol's threshold after it moved, not
  the one the window was judged against.
- A session on :meth:`~mne_rt.RTStream.connect_to_array` filters causally, as a live
  stream does, so its features have a live session's delay.
- The topomap, PSD and raw viewers get the session's last windows: a short session
  could end before they were drawn.
- ``cfc_sensor`` no longer prints pactools' progress bar to the terminal on every window.
- Latencies measured on the mock player (``mock_lsl=True``) are no longer up to a chunk too short: it
  stamps each chunk ahead of time.
- Causal multiband GEDAI no longer stops the session when a window takes longer than the window
  itself: it gets every sample since the last it cleaned.
- An error drawing the topomap no longer ends the session: it is logged once, as for the other viewers.
- The baseline that ASR, GEDAI, ORICA and the bad-channel and bad-window detectors are
  fitted on is filtered exactly as the session's windows are: notch included, without a
  start-up transient, and not twice when recorded after a session. ``notch_freq`` accepts
  any sequence, such as a tuple or an array.
- :meth:`~mne_rt.RTStream.fit_gedai` warns when multiband GEDAI is used with a session
  filter narrower than 4-30 Hz, where its calibration was not checked.
- :func:`~mne_rt.simulation.simulate_nf_session` with 128 or 256 channels puts alpha at the
  back and blinks at the front, choosing those channels by position, and no longer
  changes MNE's log level.
- NFPlot and the session report show ``hjorth`` mobility in Hz.
- With ``zscore_normalize=True``, ``signal_smoothing`` restarts on the first z-scored
  value, so the warm-up's native values no longer leak into the z-scores.
- ``individual_peak_power`` takes the strongest baseline peak in the band, and
  ``peak_alpha_freq`` resolves frequencies to ``1 / winsize`` rather than 1 Hz.
- :func:`~mne_rt.simulation.simulate_nf_session` lays out 32 channels with ``biosemi32``,
  and :func:`~mne_rt.simulation.simulate_label_rhythm` no longer writes into the working directory,
  sets MNE's log level or warns about an average reference.
- :class:`~mne_rt.preprocessing.BadChannelDetector` compares channels within their type,
  so MEG channels are no longer flat at EEG's threshold or scored against EEG.
- Single-band ``artifact_correction="gedai"`` is refused without a blink template
  instead of failing on the first window, and single-band ``fit_gedai`` and ORICA
  calibrate on the baseline filtered as the session's windows are.
- :meth:`~mne_rt.RTStream.fit_gedai` works right after the baseline, ORICA without
  online whitening keeps the signal's mean, and RawPlot's LMS gets the sampling rate.
- :class:`~mne_rt.protocols.UpDownStaircaseProtocol`'s defaults settled near 30 %
  success, not the documented 70.7 %; they are now 2 successes to harden and 1
  failure to ease.
- :class:`~mne_rt.protocols.ShamProtocol` rewarded sham windows less often until its
  pool filled, and could return the window's own result; it now draws from past
  windows only.
- :class:`~mne_rt.protocols.OperantProtocol`'s interval schedules follow the stream's
  clock in :meth:`~mne_rt.RTStream.record_main`, so replays get the same intervals.
- :meth:`~mne_rt.RTStream.record_main` refuses a
  :class:`~mne_rt.protocols.MultiBandProtocol`, which it cannot feed, rather than
  failing on the first window.
- ASR removed little: it zeroed the calibration's fixed components above a
  threshold, so an artifact with a new map spread below it on each, and 96 % of a
  movement artifact stayed. It now finds each window's own artifact directions and
  reconstructs them from the clean ones, as published.
- :class:`~mne_rt.preprocessing.BadChannelDetector` declared every channel bad with
  ``method="all"`` and a montage set: its correlation criterion divided each
  correlation by the number of samples once too often. It now flags only
  channels poorly correlated with most of their neighbours.
- ORICA removed no blinks: its whitening never left the identity, its update was
  not an ICA rule, and ``artifact_correction="orica"`` never fitted it and removed
  components picked by chance. It is now fitted on the baseline and keeps adapting,
  and a session without a blink template is refused.
- LMS artifact correction removed nothing: its step was not normalised, so on
  data in volts its weights barely moved, and in a session they restarted every
  window. It now removes most of a blink, whatever the units.
- The ``argmax_freq`` modality read 0 Hz on every window: it subtracted a 1/f
  background in V²/Hz from a spectrum in other units, and its peak fit failed.
  It now finds the peak to within a fraction of a hertz, inside the band.
- :class:`~mne_rt.viz.NFPlot`'s side panel no longer cuts off its right edge:
  it widens to fit its rows in each platform's fonts, and long modality names
  shorten with "…" and show in full on hover. Its "+" and "−" scale buttons
  show their signs again.
- :meth:`~mne_rt.RTStream.record_main` frees its windows when it returns. They
  were freed whenever Python's garbage collector next ran, which could be inside
  a later session or on another thread, and crash it.
- Each marker up to the run's last window is now counted once in ``n_markers``,
  in the first window kept that ends after it (the first window also takes those
  sent during setup). One read just after its window ended was lost, and one
  sent before :meth:`~mne_rt.RTStream.record_main` was counted as the run's own.
- ``mne-rt run --surf`` was ignored: the brain view always opened on the
  inflated surface. ``--surf flat`` without flat patches is refused before the
  session starts, not once the brain view opens after the baseline.
- :class:`~mne_rt.viz.BrainPlot` and :class:`~mne_rt.viz.EvokedBrainPlot` draw
  the fsaverage of ``subjects_fs_dir``, atlases included, rather than always
  downloading MNE's (about 700 MB).
- :class:`~mne_rt.viz.ConnectivityPlot` draws its circle of ROIs with
  MNE-Connectivity 1.0, which renamed ``plot_connectivity_circle`` to
  ``plot_circle_connectivity``.
- A viewer opened before any ``QApplication`` existed, such as
  :class:`~mne_rt.viz.BrainPlot` on its own, no longer raises
  ``AttributeError`` while sizing its window.
- :meth:`~mne_rt.RTStream.connect_to_lsl` with ``mock_lsl=True``, and so
  ``mne-rt demo``, connects about 2 s sooner.
- Two mock sessions at once no longer connect to each other's stream: each mock
  stream now has a name of its own.
- :class:`~mne_rt.viz.TopomapPlot`'s sensors and head outline stay visible on
  the dark background.
- :class:`~mne_rt.viz.ConnectivityPlot`'s trend read coherences of 0.1–0.9 as
  100–900, through a hidden ×1000 axis scale; they now read in their own units.
- :class:`~mne_rt.viz.BrainPlot`'s window and panel title bar take the panel's
  dark colour, not the system's light grey.
- :meth:`BrainPlot.record_video() <mne_rt.viz.BrainPlot.record_video>` raised
  ``TypeError`` and wrote nothing; it records again.
- :class:`~mne_rt.OSCSender`'s docs said ``python-osc`` comes with MNE-RT; it is
  the ``osc`` extra, ``pip install "mne-rt[osc]"``.
- :meth:`~mne_rt.RTStream.record_main`'s ``"artifact_rate"`` flags a window by its
  peak-to-peak amplitude, as documented, so rates can be higher than in 1.3 at the
  same threshold. EOG, ECG, stim and other non-brain channels are no longer counted,
  and MEG uses MNE's usual limits rather than the µV threshold.
- The raw file saved with ``save=("raw",)`` held each sample twice, the session's
  overlapping windows end to end; it is now the recording once, with any stretch the
  session did not read marked ``BAD_ACQ_SKIP``.
- With ``track={"snr": ...}``, one flat channel made every window's SNR n/a; flat
  channels are left out of it.

API changes
^^^^^^^^^^^

- :class:`~mne_rt.modalities.SourcePower`'s ``method`` is now ``inverse_method``, as in
  :class:`~mne_rt.modalities.SourceConnectivity` and :class:`~mne_rt.modalities.SourceGraph`; ``method`` still works,
  with a FutureWarning, until 1.6. A session's saved parameters name it ``inverse_method``.
- ``mne_rt.modalities.ModalityMixin`` is out of the API: it held only :class:`~mne_rt.RTStream`'s private helpers,
  which a modality reads through :class:`~mne_rt.SessionContext`. The name is deprecated and will be removed in 1.6.
- :class:`~mne_rt.viz.SessionMonitor` is in :mod:`mne_rt.viz` with the other viewers, though it needs no Qt;
  ``mne_rt.SessionMonitor`` and ``mne_rt.monitor`` are deprecated and will be removed in 1.6.
- :class:`~mne_rt.OSCSender` and :class:`~mne_rt.LSLSender` share one interface, :class:`~mne_rt.FeedbackSender`
  (``send``, ``send_all``, ``close``), which a new transport subclasses to go in ``record_main(outputs=)``;
  it gets the names as they are, or OSC's address-safe ones with ``address_safe_names = True``.
  ``LSLSender.push`` and ``push_value`` are deprecated and will be removed in 1.6: use ``send_all`` and ``send``.
- ``mne_rt.tools`` is deprecated and will be removed in 1.6: what it held is in :mod:`mne_rt.preprocessing`,
  :mod:`mne_rt.io` and :mod:`mne_rt.simulation`, and its helpers (``compute_bandpower`` and the others) are internal.
  Every old name, the NumPy, MNE and SciPy ones it re-exported by accident (``np``, ``welch``, …) included, answers
  with a FutureWarning saying where it is.
- :func:`~mne_rt.io.save_as_bids` is in :mod:`mne_rt.io`, as MNE's file I/O is in ``mne.io``; its ``mne_rt.tools`` name and
  the ``mne_rt.tools.bids_io`` module work with a FutureWarning until 1.6.
- The simulations are in :mod:`mne_rt.simulation`, as MNE's are in ``mne.simulation``: ``simulate_raw`` is
  :func:`~mne_rt.simulation.simulate_label_rhythm`, with keyword-only parameters, ``rng=`` (which now also seeds its noise
  and blinks) and no ``fname_save=``, and :func:`~mne_rt.simulation.simulate_nf_session`'s ``rng_seed=`` is ``rng=``.
  The ``mne_rt.tools`` names work with a FutureWarning until 1.6.
- Artifact correction and bad-channel detection are in :mod:`mne_rt.preprocessing`, as MNE's are in ``mne.preprocessing``:
  ``from mne_rt.preprocessing import ASRDenoiser``. Their ``mne_rt.tools`` names and modules work with a FutureWarning
  until 1.6.
- Each modality's defaults live in Python and are shown on its class's page
  (:ref:`modalities`); ``config_file=`` (:class:`~mne_rt.RTStream`, :func:`~mne_rt.tools.get_params`)
  is deprecated until 1.6 in favour of ``modality_params``, and the bundled
  ``config_methods.yml`` is gone.
- The built-in modalities are :class:`~mne_rt.Modality` classes in :mod:`mne_rt.modalities`. A ``_<name>`` method
  set on the stream in a built-in's place is deprecated and will be removed in 1.6: give a subclass's instance to
  ``modality=`` instead.
- :meth:`~mne_rt.RTEpochs.run` takes ``viewers=["erp"]``, as ``record_main``
  does; ``show_erp`` is deprecated and will be removed in 1.5.
- :meth:`~mne_rt.RTStream.record_main` groups its options: ``viewers`` and
  ``viewer_options``, ``normalize``, ``track``, ``outputs`` and ``save`` replace 24
  separate parameters, which still work with a FutureWarning until 1.5. Parameters
  after ``winsize`` are keyword-only.
- ``mne-rt`` commands report through a logger rather than ``print``, silenced with
  ``--verbose ERROR``; the ``fit`` methods of ASR, ORICA and LMS take ``verbose=``.
- ``hjorth`` reports complexity, or mobility in Hz with ``measure="mobility"``, rather
  than the mean of the two.
- :meth:`~mne_rt.preprocessing.GEDAIDenoiser.find_noise_components` is deprecated: GEDAIDenoiser
  removes components matching an artifact map, as RawPlot's GEDAI option now does.
- :class:`~mne_rt.protocols.UpDownStaircaseProtocol` defaults to ``n_up=2,
  n_down=1``, and :class:`~mne_rt.protocols.OperantProtocol` and
  :class:`~mne_rt.protocols.ShamProtocol` take the window's time as ``t``.
- :class:`~mne_rt.preprocessing.ASRDenoiser` and :meth:`~mne_rt.RTStream.fit_asr` default
  to ``cutoff=20`` (was 5, which now changes most clean windows), and
  :class:`~mne_rt.preprocessing.ASRDenoiser` has ``max_dims`` and ``window_len_``.
- :class:`~mne_rt.preprocessing.ORICA` has :meth:`~mne_rt.preprocessing.ORICA.fit`,
  ``n_components`` and ``mixing_``; ``learning_rate`` (now 0.03) and
  ``forgetfac`` (now 0.99) changed defaults, and ``find_blink_ic`` compares the
  template with sensor-space maps.
- The ``mu`` of :class:`~mne_rt.preprocessing.AdaptiveLMSFilter` and
  :func:`~mne_rt.tools.remove_blinks_lms` is now a normalised step in ``(0, 1]``,
  0.05 by default (was 0.01, in the data's units); both take ``sfreq``, and
  ``transform`` takes ``n_new`` for overlapping windows.
- :attr:`BrainPlot.surf <mne_rt.viz.BrainPlot.surf>` is ``None`` while the
  cortex is part unfolded.
- MNE-RT logs through the ``"mne_rt"`` logger, prefixed ``[mne-rt]``, rather
  than ``"ant"``, the package's former name; the BIDS export logs through it too.
- ``mock_lsl=True`` together with ``stream_name`` or ``stream_source_id``
  raises a ``ValueError``, since the mock stream has a name of its own.
- :class:`~mne_rt.LSLSender`'s stream is named ``"MNE-RT_NF"`` by default,
  rather than ``"ANT_NF"``; pass ``stream_name="ANT_NF"`` to keep the old name.

Documentation
^^^^^^^^^^^^^

- An example combining two features into one feedback value, with a weighted sum, the distance from baseline and a
  learned combiner side by side; each combiner's formula is now typeset.
- A :ref:`roadmap` page: what is built and the larger goals ahead, as a tree.
- :class:`~mne_rt.RTStream`'s reference lists what a session fills (``nf_data``, ``rewarded_data``, ``window_onsets``, the latencies, ...), with an example; :meth:`~mne_rt.RTStream.save` documents its saved columns and ``disconnect``.
- Two examples on source space: why source power separates left and right occipital alpha that every electrode mixes, and how many epochs an evoked response needs before its source estimate stands out from the noise.
- The references of the live viewers (:class:`~mne_rt.viz.NFPlot`, :class:`~mne_rt.viz.RawPlot`, :class:`~mne_rt.viz.BrainPlot`, ...) each have an example and describe every parameter, and no longer list Qt's event handlers (``closeEvent``, ...) as methods.
- The complete neurofeedback session example's first alpha burst starts after the baseline, so the baseline that ERD/ERS is measured against no longer holds one.
- Two study-design examples: a sham-controlled study over two sessions with transfer runs, saved in BIDS and analysed offline, and a crossover comparing a fixed and an adaptive threshold.
- The references of :class:`~mne_rt.viz.SessionReplay`, :class:`~mne_rt.viz.RunComparison` and the ERP viewers (:class:`~mne_rt.viz.ButterflyPlot`, :class:`~mne_rt.viz.TFRPlot`, ...) describe every parameter, with examples, and no longer say the ERP viewers draw ``baseline``.
- The references of :class:`~mne_rt.RTEpochs`, :class:`~mne_rt.ArrayStream` and :class:`~mne_rt.MarkerArrayStream` describe every parameter of their methods and what they return, with examples.
- The references of :class:`~mne_rt.preprocessing.ORICA`, the GEDAI denoisers, the combiners, :func:`~mne_rt.io.save_as_bids`, :func:`~mne_rt.tools.simulate_nf_session` and :func:`~mne_rt.set_log_level` describe every parameter, with examples, completing the API reference's review.
- The :ref:`visualization` page is a gallery of the viewers in five groups, each card saying what the viewer shows and when to use it, and each viewer has a page of its own.
- The references of :class:`~mne_rt.SourceModel`, :class:`~mne_rt.ROI`, :func:`~mne_rt.resolve_rois` and :func:`~mne_rt.list_rois` describe every parameter and what each method returns, with examples.
- The front page's cards are what MNE-RT is used for, and a diagram of a session, from the baseline to the replay, replaces the install and quick-start blocks; a button in the top bar switches between light and dark.
- Each page of the API reference ends with the tutorials and examples that use the object, and the names in their code link to the reference.
- New tutorial :ref:`tut-measure-latency`: a session's loop latency and each modality's time per
  window, measured and plotted.
- The :ref:`latency` page shows the distribution of the loop's latency for each chunk size and
  channel count, and each feature method's compute time, source space included, drawn by
  ``benchmarks/latency.py --plot``.
- An example on coherence and volume conduction: ``coh`` and ``imcoh`` side by side on a
  stream whose coupling changes from none to a shared source to a delayed interaction.
- **A version switcher.** The documentation is published for each version, as
  MNE's is: ``stable/``, ``dev/`` and one folder per release.
- A new front page: short, with a card per area over a loop of its viewer, and
  logos that suit both light and dark mode. On hover, a card's loop comes into view
  and zooms in, with a one-line summary over it.
- The tutorials' and examples' cards: short titles, one picture each drawn in the
  site's colours for light and dark mode (``docs/make_thumbnails.py``), and the
  front page's zoom and one-line summary on hover.
- :doc:`get_started`: from installing MNE-RT to a first session and its saved
  results, in five steps, linked from the front page. ``mne-rt demo`` now runs
  after a pip install too, on a simulated recording.
- **Tutorials**, as MNE's: short lessons that run on simulated data, starting
  with an :ref:`introduction <tut-overview>` that replaces the User Guide, and
  :ref:`real-time features <sphx_glr_auto_tutorials_features>`, each modality
  shown on a signal made to move it, :ref:`feedback protocols
  <sphx_glr_auto_tutorials_protocols>`, :ref:`artifact correction
  <sphx_glr_auto_tutorials_artifacts>` and :ref:`decoding
  <sphx_glr_auto_tutorials_decoding>`. The examples are grouped by topic, each
  card showing its figure; old links still work.
- The viewer videos are recorded again as 40-second tours of each viewer, 48 MB
  in all rather than 205, with a new one for
  :class:`~mne_rt.viz.EvokedBrainPlot`.
- In the dark theme, tabs and tables take the theme's colours rather than
  staying white.

.. _changes_1_3_1:

Version 1.3.1
--------------

*2026-11-26*

Bug fixes
^^^^^^^^^

- **mne-rt imports without a Qt binding.** ``pip install mne-rt`` installs no
  Qt binding, but ``import mne_rt``, and so the ``mne-rt`` command, raised
  pyqtgraph's ``ImportError`` without one. The viewers are now imported when
  first used: a session without windows, the report and the CLI work without
  Qt, and opening a window without a binding says to install
  ``mne-rt[pyqt6]`` or ``mne-rt[pyside6]``. The installation instructions now
  install one.
- **No fooof notice on every import.** Importing mne-rt printed fooof's
  ``DeprecationWarning`` that specparam replaces it, at every ``import mne_rt``
  and every ``mne-rt`` command. fooof is now imported when an aperiodic fit is
  made (``individual_peak_power``, ``argmax_freq``), without the notice.
- **The connectivity viewer's time axis matches the other viewers.**
  :class:`~mne_rt.viz.ConnectivityPlot` showed time before now (−60 to 0 s);
  it now runs from 0 to the time window's length, the newest values at its
  end, as :class:`~mne_rt.viz.NFPlot` and :class:`~mne_rt.viz.RawPlot` do.

Documentation
^^^^^^^^^^^^^

- The :ref:`visualization` guide presents
  :class:`~mne_rt.viz.ConnectivityPlot`, with a video, as it does the other
  viewers.

.. _changes_1_3_0:

Version 1.3.0
--------------

*2026-11-24*

New features
^^^^^^^^^^^^

- **EEG microstates as a modality.** ``microstates`` feeds back one metric of
  one microstate per window (time coverage, mean duration, occurrences, GEV or
  mean correlation): each sample of the band-passed, average-referenced window
  is assigned to the template map it correlates with best, ignoring polarity,
  as pycrostates backfits. The templates come as an array or a fitted
  pycrostates ``ModKMeans``, and ``microstates@A``/``microstates@C`` feed back
  two states at once. See :class:`~mne_rt.modalities.Microstates`.

- **Graph learning from MNE-Connectivity.** ``sensor_graph`` and
  ``source_graph`` learn their graph with
  :func:`mne_connectivity.learn_graph` (Kalofolias 2016) when mne-connectivity
  0.10 or later is installed, twice as fast per window as mne-rt's own solver,
  which is used until then and goes once 0.10 is required. The two give the same
  graph to within solver tolerance. A window of non-finite data now gives no
  graph (NaN), rather than one read as measured.

- **A live view of connectivity.** :class:`~mne_rt.viz.ConnectivityPlot`
  (``record_main(show_connectivity=True)``, ``mne-rt run --connectivity``)
  shows the pairs each connectivity modality computes, which reached the
  screen before only as their mean in the NF trace: sensor pairs as edges on
  MNE's head (:func:`mne.viz.plot_sensors`), source pairs on
  MNE-Connectivity's circle plot of every ROI of the atlas, homologous ROIs
  facing each other; each edge's colour and width follow its value, read on a
  colour bar scaled to the values on show; and beside them each pair's value over
  time, with the modality's own. A side panel, as RawPlot's, picks the
  modality, the time window (10–120 s) and the pairs shown, and pauses it. So
  it shows which connection drives the feedback. An experimenter's window, off
  by default; it costs nothing extra, as the per-pair values were computed
  already.

- **The viewer windows fit the screen.** ``record_main`` tiles the windows it
  opens over the screen's free area, the NF window with the top row to itself,
  instead of leaving each at its own size wherever the window manager put it
  (``arrange_windows=False`` leaves them; Wayland, which does not let an
  application place its windows, is left alone), and
  ``mne-rt run``/``demo-erp`` do the same for the epoch viewers, which had fixed
  positions three windows tall. Every viewer opening on its own is capped to
  the screen: RawPlot (1500 px) and BrainPlot (1600 x 1000) were wider than a
  laptop's. :class:`~mne_rt.viz.TopoPlot` and
  :class:`~mne_rt.viz.ButterflyPlot` now share the sensor layout the other
  viewers use, so one channel without a position no longer sends every
  channel to a circle.

- **The live viewers draw 2–4× faster, and slow down instead of hanging.**
  With the NF, raw and topomap windows open on 64-channel EEG at 500 Hz, the
  viewers used 1.5× the Qt event loop's time, so it could never catch up; they
  now use under three quarters of it. The pieces: :class:`~mne_rt.viz.RawPlot`
  and :class:`~mne_rt.viz.EpochPlot` draw each trace at two points per pixel
  (its minimum and maximum, so a one-sample spike keeps its height), and
  RawPlot's traces are not antialiased unless *Smooth lines* is ticked;
  :class:`~mne_rt.viz.NFPlot` rescales its y-axis only when the trace leaves
  it, which also keeps the axis still to read; *Auto-range* no longer freezes
  it, and the per-trace ×/÷ scale buttons, which the moving axis had cancelled
  out, scale the trace again; :class:`~mne_rt.viz.TopomapPlot` lays out and places its sensors
  once rather than on every frame, with an identical picture; and
  :class:`~mne_rt.viz.TopoPlot` draws 1 px lines by default (its slider goes to
  4 px), as any wider pen took 8× as long. On a machine that still cannot keep
  up, ``record_main`` stretches the raw, topomap and brain viewers' refresh
  intervals while the event loop runs late, so the windows stay responsive;
  the NF feedback keeps its full rate.

- **Opt-in causal Haar multiband GEDAI.**
  :class:`~mne_rt.preprocessing.AdaptiveMultibandGEDAIDenoiser` uses delayed pyGEDAI
  Haar reconstruction kernels, finite trailing covariance epochs (six cycles
  by default), and baseline-calibrated SENSAI sensitivities with per-chunk
  eigenvalue cutoffs. Enable it with ``RTStream.fit_gedai(multiband="causal")``;
  the single-band default and its existing positional arguments are unchanged.
  ``RTStream`` processes unique samples in chunks of at most 50 ms, discards
  startup calibration history, and assembles analysis windows with aligned
  source timestamps. Missing samples stop the run with an explicit logged
  error. Multiband calibration is EEG only; ``fit_gedai`` refuses it for MEG.
  ``latency`` and ``delay_samples`` report fixed reconstruction delay, not
  compute time. Optional ``causal_prefilter_mode`` and
  ``causal_broadband_pass=False`` select shorter cascades or wavelet-only
  processing and require recalibration. This is not an accuracy guarantee
  or a zero-latency implementation; see :ref:`denoising-gedai`.
  It needs the optional ``gedai`` package — ``pip install "mne-rt[gedai]"`` —
  which is PolyForm Noncommercial licensed, unlike mne-rt's BSD-3-Clause; see
  the README before commercial use. ``gedai`` is not installed by default or by
  ``mne-rt[full]``, so mne-rt itself stays BSD-3-Clause unless you opt in.

- **Wearable Sensing DSI headsets.** :meth:`~mne_rt.RTStream.connect_to_lsl`
  takes ``device="dsi"`` for streams published by ``dsi2lsl``. That tool names
  every channel after its reference (``"O1-A1/2-A2/2"``), which matches no
  montage, and declares its trigger and auxiliary inputs as EEG. With
  ``device="dsi"`` the suffix is stripped and ``TRG``, ``X1``–``X3``, ``A1``
  and ``A2`` are retyped, so ``pick_types="eeg"`` keeps the scalp channels and
  a montage that knows the DSI-24's ``T3``–``T6`` labels (``colin27_1020``)
  applies. ``mne-rt baseline`` and ``mne-rt run`` gain ``--device dsi``, which
  also defaults the montage to ``colin27_1020``.

- :class:`~mne_rt.RTStream` accepts either name of the montages MNE 1.13
  renamed (``"standard_1020"`` is now ``"colin27_1020"``, and likewise for
  ``standard_1005``, ``_alphabetic``, ``_postfixed``, ``_prefixed`` and
  ``_primed``) and uses the one the installed MNE has. Before, the new names
  were refused on MNE < 1.13, and on MNE 1.13 the old ones were.

- ``mne-rt baseline`` and ``mne-rt run`` gain ``--stream-name`` to select the
  live LSL stream.

- **A clickable scalp map to pick channels**, shared by
  :class:`~mne_rt.viz.RawPlot`, :class:`~mne_rt.viz.CompareEvoked` and
  :class:`~mne_rt.viz.TFRPlot`. In :class:`~mne_rt.viz.RawPlot` a click shows
  or hides a channel and a right click marks it bad. Channels without a
  position are listed in columns at the edge of the map.

- :class:`~mne_rt.viz.TopomapPlot` takes ``interpolate_bads`` (default
  ``True``): bad channels are estimated from the good ones by spherical-spline
  interpolation and drawn like the other sensors. Its ``push`` accepts a window
  of the good channels only, as ``StreamLSL.get_data`` returns by default.

- **Tested on Linux, macOS and Windows**, on Python 3.11–3.14, and against both
  the oldest dependency versions mne-rt allows and the coming ones (nightly
  NumPy, SciPy, Matplotlib and MNE). This found the SciPy 2.0 and MNE 1.14
  breakages fixed below.

Bug fixes
^^^^^^^^^

- **sensor_graph runs, on the pairs it is configured with.** The graph
  learning behind it raised on any graph of more than two nodes, so it could
  not run on a real recording: it applied the degree map twice in evaluating
  its objective. It also paired the first configured pair's channels with the
  second's (C3–F3 and C4–F4 for ``[["C3", "C4"], ["F3", "F4"]]``), as
  ``sensor_connectivity`` once did, and averaged two whole rows of the graph
  rather than the pairs' edge weights, less a constant 0.025. Its value is now
  the mean weight, in [0, 1], of the configured edges. ``source_graph`` over
  two ROIs, the default, now warns that its single edge's weight does not
  depend on the data: it is 1.0 in every window.

- **save_as_bids works with mne-bids installed**. With ``mne-bids`` installed,
  every call failed: the recording, made live, is in memory, which
  ``write_raw_bids`` refuses unless asked to convert it, and the subject was
  already in the ``participants.tsv`` mne-rt had written first. It is now
  written as BrainVision (BIDS-EEG does not take FIF), with ``pybv`` added to
  the ``bids`` extra, and an ImportError from inside mne-bids is raised rather
  than silently falling back to the minimal layout.

- **mne-rt imports under SciPy 2.0 and MNE 1.14**. ``pactools`` imports
  ``scipy.interpolate.interp2d``, which SciPy 2.0 removes, and was imported with
  the package, so ``import mne_rt`` itself failed; it is now imported only by the
  ``cfc_sensor`` modality, which says what to install if it cannot. The tests
  and the motor-imagery example no longer use the ``"standard_1020"`` /
  ``"standard_1005"`` montage names, which MNE 1.14 rejects.

- **record_main now raises when the acquisition loop fails**
  (`#49 <https://github.com/mne-rt-org/mne-rt/issues/49>`__). An exception in
  the acquisition thread — a stream that stopped delivering data, a modality
  that raised — was logged and then lost, so
  :meth:`~mne_rt.RTStream.record_main` returned as if the run had succeeded and
  a script, or ``mne-rt run``, could not tell. It is now re-raised unchanged
  once the session has been saved and the windows closed; what was recorded
  before the failure stays in ``nf_data`` and on disk. A window that failed
  before its feedback was delivered is dropped, so every saved column, and the
  raw recording, ends on the same window — before, one modality could be a
  window ahead of another.
  :meth:`~mne_rt.RTStream.run_blocks` raises too, without running the remaining
  blocks, disconnects as at the end of a full sequence, and keeps the blocks
  that finished in ``block_results``. **Code that
  relied on record_main returning after a failed run will now see the
  exception.**

- ``ArrayStream`` now assigns unique sample-clock timestamps and paces chunks
  against cumulative sample deadlines instead of assigning one timestamp to
  every sample in a chunk.
- **GEDAI's eigenvalue polarity was inverted in leadfield mode**
  (`#47 <https://github.com/mne-rt-org/mne-rt/issues/47>`__).
  :meth:`~mne_rt.preprocessing.GEDAIDenoiser.fit_from_leadfield` solves
  ``C w = lambda R_lead w``, so a large ``lambda`` means sensor variance that
  the leadfield cannot explain: the artifact end. The class and method
  docstrings stated the opposite, and
  :meth:`~mne_rt.preprocessing.GEDAIDenoiser.find_noise_components` always returned the
  smallest-``lambda`` components, the band-filter convention. A caller following
  the docs after ``fit_from_leadfield`` therefore removed brain signal and kept
  the artifact. ``find_noise_components`` now returns the largest-``lambda``
  components in leadfield mode and the smallest in band-filter mode, and the
  docstrings describe both. **Code calling ``find_noise_components`` after
  ``fit_from_leadfield`` now gets different indices.** No shipped pipeline was
  affected: the live raw viewer and the gallery example fit in band-filter mode,
  and :class:`~mne_rt.RTStream` selects GEDAI components by template
  correlation. Reported by Tomas Ros.

- **The CLI and** ``connect_to_lsl()`` **could not reach a live device without a
  stream name.** With no ``stream_name`` or ``stream_source_id``,
  :meth:`~mne_rt.RTStream.connect_to_lsl` looked for the source ID of its own
  mock player, which only exists with ``mock_lsl=True``, so the documented
  ``nf.connect_to_lsl()`` — and every non-mock ``mne-rt baseline`` / ``run`` —
  timed out. It now connects to the only signal stream on the network, leaving
  out marker streams, and raises if there are several.

- **The raw viewer stayed on "Waiting for data …" whenever** ``picks`` **was
  set.** :class:`~mne_rt.viz.RawPlot` was built for the picked channels but fed
  every channel, and ``push`` drops a chunk of the wrong shape without a word.
  The viewer now shows every good channel, whatever ``picks`` the feature uses.

- **The topomap raised** ``IndexError`` **on every update, and the brain display
  stayed empty, whenever** ``picks`` **was set.** Both span every good channel but
  were handed the feature's picked window. They now receive the full window, cut
  from the same fetch as the analysed one.

- **A channel-type** ``picks`` **(e.g.** ``"eeg"`` **) or a list out of recording
  order described the wrong channels.** The stream returned only that type, or
  the list in the order given, while every channel-dependent step (modalities,
  baseline, inverse) was handed a description of all good channels in recording
  order. Both now agree, and the baseline is cut to the same channels before
  ERD/ERS, laterality, peak frequency, GEDAI and ASR compare or fit against it.
  A name in ``picks`` that the stream does not have, or a list of only bad
  channels, now raises instead of being dropped.

- ``save(raw_data=True)`` after a run with ``picks``, or with bad channels,
  raised in ``RawArray`` and wrote no raw FIF: the analysed windows were wrapped
  in the info of every channel.

- **Microvolt streams were treated as volts throughout.** Devices such as DSI
  headsets stream µV and say so in the LSL metadata, which mne-lsl records as
  ``unit_mul`` but does not apply. The raw viewer drew every trace a million
  times too large, every window crossed the artifact threshold, band power was
  off by 10¹², and the saved FIF files held µV labelled as V.
  :meth:`~mne_rt.RTStream.connect_to_lsl` now converts such streams to SI units
  as they are read, and declares them as SI; ``nf.get_data()`` returns SI too,
  while ``nf.stream.get_data()`` still returns the samples as sent.

- A failure while updating the raw viewer is logged once instead of being
  swallowed, so an empty viewer can be told apart from a stream with no data.

- The brain display band-passes each window with an IIR filter. The FIR it used
  for an 8–13 Hz band was longer than a 1 s window, distorting it and warning
  on every update.

API changes
^^^^^^^^^^^

- ``bufsize_baseline`` in :meth:`~mne_rt.RTStream.connect_to_lsl` is
  deprecated. It was documented as the buffer size for the baseline but never
  used: the stream has one buffer, sized by ``bufsize_main``, and
  :meth:`~mne_rt.RTStream.record_baseline` reads it in chunks. Passing it now
  raises a ``FutureWarning``; it will be removed in a future release.
- :meth:`~mne_rt.RTStream.save` raises ``ValueError`` for a ``format`` other
  than ``"json"``, which was accepted and ignored, before it disconnects or
  writes anything.
- :meth:`~mne_rt.RTStream.record_baseline` raises ``ValueError`` when
  ``winsize`` is larger than the stream's buffer (``bufsize_main``). The stream
  returns at most its buffer, so part of every chunk was silently missing from
  the baseline.
- ``source_graph`` needs at least three ROIs and ``sensor_graph`` at least
  three channels, and both check ``alpha > 0`` and ``beta >= 0`` before the
  session starts. Over two nodes the one learned edge weighs the same in every
  window, so a two-ROI ``source_graph``, the old default, fed back a constant;
  the default configuration now has four ROIs.

Numeric output changes
^^^^^^^^^^^^^^^^^^^^^^

**Graph modalities.** mne-rt's own graph learning now scales distances by their
mean, as MNE-Connectivity's does, rather than by their maximum. The same
``alpha`` and ``beta`` used to give a graph about three times as dense, and
``sensor_graph`` and ``source_graph`` values change accordingly; the two
learners now agree (correlation 1.0 across 4–64 nodes). ``source_graph`` is
also plotted on a 0–1 scale, like ``sensor_graph``.

.. _changes_1_2_0:

Version 1.2.0
--------------

*2026-09-23*

New features
^^^^^^^^^^^^

- **The session report now describes the session.**
  :meth:`~mne_rt.RTStream.create_report` produced four blocks — the baseline
  recording, a PSD, the feature traces plotted against *window index*, and a
  five-row table — and knew nothing about anything added since 1.1.0. It now
  renders sections for the session summary, the neurofeedback traces, markers
  and gating, data quality, the source-space configuration, the baseline, and a
  dictionary of every saved column.

  The traces are drawn on a **real time axis** from the recorded window onsets,
  with the gated conditions shaded and the rewarded windows marked, so a trace
  can be read against a stimulus log. When no onsets were recorded the report
  falls back to the nominal ``index × hop`` grid and *says so* in the caption —
  the acquisition loop drifts away from that grid, which is why the onsets are
  recorded in the first place.

  Two failures the old report could not show are now called out in the report
  itself. **A session where the gate never opened** rendered identically to a
  healthy one, even though the subject received nothing for the entire run; it
  now carries a red callout naming the likely causes. And a run whose feature
  computation **exceeds the hop** — so the loop cannot keep up and feedback lags
  the subject — is flagged against the measured latency.

  The summary is rendered from the same ``meta`` block
  :meth:`~mne_rt.RTStream.save` writes into the JSON, so the report and the
  saved record cannot disagree. Axis labels come from the same tables the live
  :class:`~mne_rt.NFPlot` window uses, for the same reason.

  The filename now carries the BIDS ``run-`` entity, so the blocks of a
  :meth:`~mne_rt.RTStream.run_blocks` session each get their own report instead
  of overwriting one another; pass ``run=`` to name one explicitly. The
  combined trace — the signal the subject actually saw when a combiner is used —
  is plotted, having previously been dropped.

  Sections whose data a session does not have are omitted, so a plain
  sensor-space run produces a shorter report rather than empty panels.

- **The neurofeedback loop can now read an experiment's markers, and gate
  feedback on them.** :meth:`~mne_rt.RTStream.record_main` had no event
  awareness at all: a saved session could not say which windows were task and
  which were rest, and feedback ran continuously whether or not the subject was
  being asked to do anything. Attach the stimulus program's marker outlet with
  :meth:`~mne_rt.RTStream.connect_marker_stream`, and every analysis window is
  tagged with the condition that was running; pass ``gate_conditions`` to
  :meth:`~mne_rt.RTStream.record_main` to restrict feedback to chosen
  conditions.

  A window outside the gate still computes its feature and is saved, so the
  trace stays dense — but no protocol is evaluated for it, and **nothing is
  sent over OSC or LSL**. Not evaluating is what "do not update" has to mean
  for a stateful protocol, and the silence lets the stimulus program hold its
  own display state rather than being handed a value it should not show.

  The condition is a *latch*: the label of the most recent marker at or before
  the window's end. With 50 % overlap most windows contain no marker at all, so
  a containment rule would leave them unlabelled. ``n_markers`` counts markers
  arriving since the previous window ended, which partitions the run — counting
  markers *inside* each window would count most of them twice. The markers
  themselves are saved under ``"markers"`` as ground truth, since every
  per-window column is a lossy projection of them.

  :class:`~mne_rt.MarkerArrayStream` and
  :meth:`~mne_rt.RTStream.connect_marker_array` replay a fixed marker schedule
  with no LSL networking, which is what makes a gated session testable and
  demonstrable offline. :class:`~mne_rt.ArrayStream` cannot serve: it assumes a
  sampling rate throughout, and a marker stream is irregular.
- ``connect_to_lsl`` gained ``processing_flags``, forwarded to mne-lsl. Pass
  ``"all"`` to enable ``clocksync`` when markers are published from a second
  machine; ``connect_marker_stream`` enables it for itself by default and warns
  when the M/EEG stream was connected without it. Two LSL streams share a time
  base only once their clocks are synchronised — otherwise every marker lands
  in the wrong window with nothing to report it.
- **Every analysis window now carries its own onset.** Sessions previously saved
  only a start time, leaving a window's time to be inferred as
  ``index * winsize/2``. That inference is not sound. It drifts — measured at
  ~0.4 s over a 600 s run for a light configuration, and worse as the
  per-window computation approaches the hop — and any window dropped for being
  the wrong length shifted every later index silently, with no record that it
  had happened. Most importantly it cannot produce an absolute time at all,
  which is what aligning against a stimulus log requires.
  :meth:`~mne_rt.RTStream.record_main` now records the real onset and duration
  per window, exposed as
  :attr:`~mne_rt.RTStream.window_onsets` / ``window_durations`` and saved under
  a ``"windows"`` block in the session JSON: ``onset`` relative to the first
  window, ``duration``, and ``onset_lsl`` on the absolute LSL clock, which is
  the one that aligns directly against a stimulus log.
- ``record_main`` now writes the BIDS ``_beh.tsv`` table by default
  (``save_tsv=True``). It previously wrote only the session JSON, so the
  per-window table never reached disk unless ``save()`` was called by hand. The
  table leads with ``onset`` and ``duration`` as BIDS requires, and the session
  JSON gained a ``"columns"`` block describing every column — BIDS would put
  that in a ``_beh.json`` sidecar, but that filename is already the session
  payload's.
- A window dropped for having the wrong number of samples is now counted
  (``meta["n_short_windows"]``) and explained once in the log. This is a
  deterministic failure rather than an occasional one: ``winsize * sfreq`` is
  truncated when sizing the window but rounded up when fetching it, so a
  non-integral product silently discards *every* window and produces an empty
  session.
- **:class:`~mne_rt.RTEpochs` can now cut epochs on a separate LSL marker
  stream**, which is what a PsychoPy paradigm publishes. Until now the event
  codes had to arrive on a ``"stim"``-type channel *inside* the M/EEG stream
  itself, so an amplifier bridged to LSL without a stim channel could not
  trigger an epoch at all. Pass ``event_stream_name`` (or ``event_source_id``)
  to :meth:`~mne_rt.RTEpochs.connect_to_lsl`, and ``event_channels`` then names
  a channel of that stream.

  When an event stream is used, both streams are connected with
  ``processing_flags="all"``: two LSL streams share a time base only once their
  clocks are synchronised, and without it markers published from a second
  machine sit at an arbitrary offset from the data, so every epoch is cut in
  the wrong place and nothing reports it.

  The publisher has three requirements, each documented with a runnable snippet
  on :meth:`~mne_rt.RTEpochs.connect_to_lsl`: the outlet must be **numeric**
  (mne-lsl refuses string streams outright, and ``"string"`` is the format most
  PsychoPy marker examples use), it should **label its channel** — an
  unlabelled outlet is exposed as ``"0"`` — and the codes must be positive
  integers no greater than 32767.

Numeric output changes
^^^^^^^^^^^^^^^^^^^^^^

**Standardisation no longer depends on the units of your feature.** If you use
``zscore_normalize=True``, :class:`~mne_rt.protocols.ZScoreProtocol`,
:class:`~mne_rt.protocols.TransferProtocol`,
:class:`~mne_rt.protocols.RLProtocol`,
:class:`~mne_rt.protocols.ThresholdProtocol` or
:class:`~mne_rt.ZScoredNormCombiner` on a power-like modality, **the numbers
this version produces differ from 1.1.0 — the previous ones were wrong.**

Every running standard deviation was floored with an absolute constant
(``1e-6``, or ``1e-9`` in the combiners). EEG band power is ~1e-12 V²/Hz and MEG
~1e-24 T²/Hz, so for those features the floor did not *guard* the standard
deviation, it *replaced* it: measured on synthetic EEG band power, a z-score
that should have been 1.0 came out as 7.9e-9, and on MEG, 9.0e-21. Rewards
therefore almost never fired, and the adaptive threshold line sat
indistinguishably close to the mean. Features of order 1 — connectivity,
entropy, laterality, ``erd_ers`` — were unaffected, which is why this went
unnoticed.

There is now no floor. A standard deviation is used exactly as observed,
whatever its magnitude, and the only special case is a signal with *no* spread,
which has no z-score and yields ``0.0`` — no crossing, no reward. Affected
modalities: ``sensor_power``, ``individual_peak_power``, ``source_graph`` and,
marginally, ``scp``.

Two consequences worth expecting:

- ``current_threshold`` moves. On ``sensor_power`` it was ``mean ± 5e-7`` — far
  outside the data — and is now a real ``mean ± zscore_threshold × σ`` boundary,
  so the dashed line on :class:`~mne_rt.viz.NFPlot` finally sits where the
  rewards are.
- With ``zscore_normalize=True`` the plot's display scales are now ``1.0``,
  since the traces are in standard deviations rather than native units. The
  raw value is still passed through during the warmup windows, so the trace
  sits flat near the axis origin until normalisation engages.

``min_std`` (on :class:`~mne_rt.protocols.ZScoreProtocol` and ``--zscore-min-std``)
now defaults to ``None``, meaning no floor. Passing a float keeps its old
meaning exactly, so an existing script that set one explicitly is unaffected.
The CLI help and :doc:`cli` previously advised choosing a floor below your
signal's magnitude (``1e-15`` for ``sensor_power``); that advice is obsolete and
has been removed — passing a floor now *opts back into* the old behaviour.

Bug fixes
^^^^^^^^^

- **``instantaneous_phase`` now works.** It was listed in
  ``config_methods.yml`` and documented as a modality in the tutorial, the CLI
  reference and the modality guide, and it had a display scale and a
  visualisation test — but :class:`ModalityMixin` had no
  ``_instantaneous_phase`` method, so
  ``record_main(modality=["instantaneous_phase"])`` raised
  ``NotImplementedError``. The dispatch method is now implemented on top of
  ``compute_instantaneous_phase``, returning the phase in radians at the
  window's last sample.

- **Neurofeedback values were never sent over LSL.**
  :class:`~mne_rt.LSLSender` passed a Python list to mne-lsl's
  ``StreamOutlet.push_sample``, which asserts a NumPy array for numeric
  streams — on every version this package supports, not only recent ones — so
  every push raised. Because :meth:`~mne_rt.RTStream.record_main` reports only
  the *first* delivery failure and then carries on, a session ran to
  completion, saved its results and published nothing: a display subscribing to
  the outlet stayed frozen behind a single warning line. The sample is now
  built as a ``float32`` array of the outlet's width, which is also the
  outlet's own dtype. The tests mocked the LSL backend, and a mock accepts a
  list, so nothing caught it; they now assert the type of the pushed sample,
  and one test pushes through a real outlet.
- **:meth:`~mne_rt.RTStream.create_report` raised on a baseline-only session.**
  It read ``self.modality``, which is assigned only inside
  :meth:`~mne_rt.RTStream.record_main`, so building a report after recording
  just a baseline died with ``AttributeError`` — despite the docstring and the
  1.0.2 changelog entry both promising a ``RuntimeError``. It now raises the
  documented error, naming ``record_baseline``. The CLI had been hiding this
  behind a bare ``except Exception``.
- **:meth:`~mne_rt.RTStream.create_report` raised for MEG sessions.**
  ``include_psd=True`` passed a single Matplotlib axes to the spectrum plot,
  which needs one per channel type — so any MEG session, with both
  magnetometers and gradiometers, failed with ``axes must be an array-like of
  length 2``.
- **Fifty lines of :meth:`~mne_rt.RTStream.create_report` were dead code.** The
  sensor-layout and glass-brain block sat inside a bare triple-quoted string, so
  it never ran, while the docstring advertised exactly that content — and a
  1.2.0 instanced-naming fix was applied inside it. It referenced the
  ``brain_label_1``/``brain_label_2`` keys deprecated in 1.2.0 and could not
  render the ROI lists ``source_connectivity`` now accepts. The source-space
  configuration is now reported as a table, which also means the report no
  longer needs the optional 3-D visualisation dependencies.
- **Every :class:`~mne_rt.RTEpochs` epoch carried a trailing all-zero sample.**
  The epoch buffer was sized as ``round((tmax - tmin) * sfreq) + 1``, but
  mne-lsl produces ``ceil((tmax - tmin) * sfreq)`` samples with
  ``endpoint=False`` — one fewer. The last column was therefore never written,
  so it stayed at zero: a step to zero at the end of every epoch, biasing any
  average taken over the full window, and a reported ``tmax`` one sample past
  the truth. The width and ``tmin`` now come from
  :attr:`~mne_lsl.stream.EpochsStream.times` rather than being re-derived.
- **:meth:`~mne_rt.RTEpochs.connect_to_lsl` left stale handles behind.**
  Reconnecting without an event stream after a session that used one passed the
  now-disconnected marker stream to ``EpochsStream``, which refuses it — so the
  second connection failed with an error about a stream the caller had not
  asked for. A failure during setup also stranded a running mock player and a
  connected stream, with ``_connected`` still ``False`` so the caller had no
  handle to clean up with; setup is now unwound on the way out.
- **A sensor-space baseline no longer downloads 700 MB of anatomy.**
  :meth:`~mne_rt.RTStream.record_baseline` ended with an unconditional
  :meth:`~mne_rt.RTStream.compute_inv_operator`, which for the default
  ``subject_fs_id="fsaverage"`` calls :func:`mne.datasets.fetch_fsaverage` —
  so *every* baseline reached across the network for a head model, including
  the many sessions that only ever compute sensor-space features. It made an
  OSF outage look like a library failure, and it was a recurring source of red
  CI on tests that never touch a source. The four sensor-space tests it
  affected go from 47.7 s to 17.3 s with the anatomy already cached; on a cold
  machine the difference is the download itself.

  The head model is now built on first use — by a source-space modality, by the
  brain-activation display, or by calling ``compute_inv_operator()`` directly,
  which is also how you pass it non-default arguments. Nothing about a
  source-space session changes except *when* the model is built; a sensor-space
  session never builds one at all. The ``inv/`` files therefore appear at that
  point rather than at the end of the baseline, and :attr:`~mne_rt.RTStream.inv`
  is no longer set by ``record_baseline`` alone.
  :meth:`~mne_rt.RTStream.fit_gedai` triggers the build too when
  ``use_leadfield=True``, since it reads the forward solution and would
  otherwise fall back to band-filter mode — a different denoising algorithm —
  with only a log line to say so.
- **Feedback fired during the z-score warmup.** ``_apply_zscore`` passes the
  raw value through until a modality has ``zscore_warmup`` windows behind it,
  but the per-modality protocol was evaluated on those windows regardless. With
  ``zscore_normalize=True`` the subject was therefore rewarded on native-unit
  values — band power is ~1e-12 V²/Hz — against a z-score-calibrated threshold,
  which is random reinforcement at the start of every run. The combiner path
  already guarded against this; the per-modality path now does too. The gate is
  per-modality rather than the combiner's ``all(...)``, which would block one
  band's protocol because another band had not warmed yet.
- An exception anywhere in the acquisition thread used to leave
  :meth:`~mne_rt.RTStream.record_main` running forever: the Qt event loop exits
  only when the thread signals that it is done, and that signal was the last
  statement of a body that had already raised. Nothing was saved and the call
  never returned. The signal is now sent from a ``finally``.
- **:meth:`~mne_rt.RTStream.run_blocks` never worked past the first block.**
  :meth:`~mne_rt.RTStream.record_main` ends by calling
  :meth:`~mne_rt.RTStream.save`, which disconnects the stream, so block 2 read
  from a stream that was already gone. Headless that produced an *empty*
  session written over block 1's files — silent data loss — and with the plot
  windows open the Qt event loop never returned, because it only quits once the
  acquisition thread reports finishing, and that thread had died. The feature is
  documented in the tutorial and has its own combiner handling in
  ``record_main``, so it was plainly meant to work; its two tests only checked
  that the method exists and that an empty list raises.

  :meth:`~mne_rt.RTStream.save` gained ``disconnect=True`` and
  ``record_main`` the same, both defaulting to today's behaviour;
  ``run_blocks`` keeps the stream up until the last block. Reconnecting between
  blocks would not have been enough — ``save`` also stops the mock player, and
  ``connect_to_lsl`` builds a new one.
- **Each block overwrote the previous block's files.** The session stem carried
  no BIDS ``run-`` entity, so every block wrote the same JSON, TSV, delays and
  raw FIF. ``record_main`` gained ``run=``, and ``run_blocks`` numbers its
  blocks ``run-01``, ``run-02``, … A session that does not set it keeps exactly
  the filenames it had.
- **Filters compounded across blocks.** ``record_main`` applied the bandpass and
  notch on every call, and both mne-lsl and :class:`~mne_rt.ArrayStream`
  *accumulate* rather than replace — so block 2 ran through two band-passes and
  block 3 through three. They are now applied once per connection.
- The feature-extraction thread pool is shut down when
  :meth:`~mne_rt.RTStream.record_main` returns. Nothing joined it before, so the
  brain-activation task could still be computing an inverse solution while the
  session was being written to disk.
- ``run_blocks`` kept only three of each block's results; rewards, window
  onsets and durations, dropped-window counts, artifact counts and the delay
  traces were overwritten by the next block and lost. They are all in the new
  :attr:`~mne_rt.RTStream.block_results`.
- Every plot window is closed at the end of a session, not only
  :class:`~mne_rt.viz.NFPlot` — a second block used to stack a fresh set on top
  of the last.
- ``ArrayStream`` timestamped its samples with ``time.time()`` while the
  acquisition loop runs on ``local_clock()`` — the Unix epoch against
  seconds-since-boot, about 1.8e9 seconds apart. Any timing derived from the
  offline/test stream was therefore on a different clock from the live one.
- The two behavioural-TSV writers (:meth:`~mne_rt.RTStream.save` and
  :func:`~mne_rt.io.save_as_bids`) were independent implementations that had
  already drifted apart on float formatting and on ragged-column padding. They
  now share one function, so a column written by both is written identically,
  and :func:`~mne_rt.io.save_as_bids` gains the ``_beh.json`` sidecar it
  never wrote. Which columns appear still depends on what each caller supplies:
  ``save_as_bids`` passes feature values only, while a session written by
  ``record_main`` also carries timing, reward and SNR columns.
- **The adaptive z-score tracked the wrong statistic.** With ``zscore_alpha >
  0``, :meth:`~mne_rt.RTStream.record_main` exponentially averaged
  ``abs(value - mean)`` — the mean absolute deviation, ≈0.798σ for Gaussian
  input — into a variable seeded with a standard deviation, inflating every
  z-score by roughly 25% on top of the floor problem. It now uses the standard
  EMA-weighted variance recursion. The mean and the variance are also advanced
  from the same ``delta``; previously the variance used the pre-update mean
  while the returned z-score used the post-update one.
- Standard deviations are now sample (``ddof=1``) throughout. Two of the three
  estimators already were, so a :class:`~mne_rt.protocols.ZScoreProtocol`
  threshold line was drawn over a trace standardised by a different convention —
  a 5.4% mismatch at the default warmup, and 41% at ``zscore_warmup=2``.
- :class:`~mne_rt.GeometricMeanCombiner` clipped every input to ``floor`` before
  taking its logarithm. For band power (~1e-14) against the ``1e-9`` default
  that meant *all* inputs clipped, so the result was the constant ``1e-9``
  regardless of the data. ``floor`` now defaults to ``None``: positive values of
  any magnitude pass through, and a non-positive one — for which the geometric
  mean is undefined — is dropped from the product rather than clamped.
- :class:`~mne_rt.protocols.TransferProtocol` now rejects a prior recording with
  zero variance at construction, naming the file. Such a prior cannot seed a
  z-score, and under the new rule it would otherwise produce no reward for an
  entire session with nothing to indicate why.
- :class:`~mne_rt.ZScoredNormCombiner` now requires ``warmup >= 2``, which its
  sample-variance baseline needs.

.. _changes_1_1_0:

Version 1.1.0
--------------

*2026-07-29*

New features
^^^^^^^^^^^^

- **The same modality can now run several times in one session.** A modality
  name may carry an instance label after an ``"@"``, so
  ``modality=["source_connectivity@theta", "source_connectivity@alpha"]``
  computes one measure in two bands at once — previously impossible, because
  :meth:`~mne_rt.RTStream.record_main` used the modality name as both the
  dispatch key and the key for every piece of per-window state, so a repeated
  name collapsed the two into one. The base modality still selects the config
  entry and the compute function; the full name distinguishes the instances
  everywhere they surface: plot traces, protocol keys, combiner feature names,
  OSC addresses, LSL channels and saved columns. In ``modality_params``, a key
  naming a base modality applies to all its instances and an instance's own
  entry takes precedence, so shared settings need only be written once.
  Protocols are stateful, so each instance needs its own protocol object;
  passing one keyed by a base modality that has instances now raises rather
  than quietly firing a single protocol several times per window.
- ``LSLSender`` now publishes its channel names in the stream description.
  They were previously stored on the sender and dropped before the outlet was
  built, despite the documented behaviour, leaving subscribers to identify
  values by position — ambiguous as soon as two channels share a base modality
  and differ only by instance label.
- The sensor → ROI operator is cached alongside the forward model, so several
  instances of a source modality that share an ROI set build it once rather
  than once each.
- **Feature combiners are now wired into the live loop.** The four
  :class:`~mne_rt.FeatureCombiner` subclasses existed and were unit-tested, but
  nothing ever called them: :meth:`~mne_rt.RTStream.record_main` had no way to
  use one, despite the base class documenting otherwise. It now accepts
  ``combiner=`` (and ``combined_name=``), reducing the per-modality values to a
  single scalar once per window, after z-scoring and smoothing. The result is an
  additional trace — the per-modality ones are kept — and is treated as a
  modality throughout: plotted, saved, broadcast over OSC/LSL, and able to drive
  its own protocol. Mixing features in native units without
  ``zscore_normalize=True`` warns, since the largest-scale feature would
  otherwise dominate — except for :class:`~mne_rt.ZScoredNormCombiner`, which
  normalises internally. :class:`~mne_rt.GeometricMeanCombiner` warns about the
  opposite combination: it takes a logarithm, so the negative half of a z-score
  distribution is floored and collapses the result.
  The combined trace is held at ``0.0`` until every feature's z-score has warmed
  up, so it never mixes native units and then jumps by orders of magnitude when
  normalisation engages.

- **Source-space connectivity between arbitrary ROI pairs.**
  ``source_connectivity`` previously *required* one left-hemisphere and one
  right-hemisphere label and rejected anything else, so a within-hemisphere
  pair — Broca ↔ Wernicke, say — was impossible, as was any pair involving a
  subcortical structure. It now takes a list of ``rois`` and explicit
  ``pairs``, in any combination of hemispheres and of cortical/subcortical
  regions, and reports the mean across pairs (``signed: true`` keeps the
  lead/lag sign instead of the magnitude).
- All three source modalities (``source_power``, ``source_connectivity``,
  ``source_graph``) now run on :class:`~mne_rt.SourceModel`'s cached operator
  and share one forward model and beamformer per ``(method, atlas)``, so
  running the same measure in several frequency bands no longer rebuilds the
  head model for each. ``source_graph`` gained ``pair`` for naming the edge to
  report, and ``source_connectivity`` gained ``inverse_method`` — its
  ``method`` is the *connectivity metric*, which was ambiguous before.
- Minimum-norm inverses now also use the cached-kernel path, recovered by
  pushing an identity "recording" through
  :func:`~mne.minimum_norm.apply_inverse_raw` (public API, exact for ``MNE``
  and to floating point for the noise-normalised methods). Surface source
  modalities get *faster* as a result: measured per window, dSPM drops from
  69 ms to 1.1 ms and MNE from 17 ms to 1.1 ms.
- Phase-based connectivity metrics are now refused on a magnitude source
  estimate. A free-orientation solution combines three orientations by norm,
  discarding phase, so ``imcoh``/``plv``/``wpli`` computed on it are
  meaningless; they raise instead of returning a plausible-looking number.
- **Volume source spaces and subcortical ROIs.**
  :class:`~mne_rt.RTStream` accepts ``source_space="volume"``, building a
  volumetric grid instead of a cortical surface. This makes subcortical
  structures — hippocampus, amygdala, thalamus — reachable for the first
  time; they do not exist on the cortical surface at all. FreeSurfer's
  ``aparc+aseg`` atlas carries cortical parcels *and* subcortical structures,
  so one volume source space covers both without needing a mixed model.
  ``compute_inv_operator(volume_labels=[...])`` restricts the grid to just
  the labels you need, which takes a whole-brain 5 mm grid from ~14 600
  source points down to a few hundred.
- **New** :mod:`mne_rt.source` **module** with :class:`~mne_rt.SourceModel`,
  :class:`~mne_rt.ROI`, :func:`~mne_rt.resolve_rois` and
  :func:`~mne_rt.list_rois`. ROIs are named groups of atlas labels, so
  ``"Broca"`` can expand to pars opercularis ∪ pars triangularis and still
  behave as one region.
  :meth:`~mne_rt.SourceModel.roi_kernel` collapses the whole
  beamformer-plus-label-extraction chain into a single
  ``(n_roi, n_channels)`` matrix, built once. Applying it is a ~10 µs matmul
  instead of a ~650 ms round trip through
  :func:`~mne.extract_label_time_course`, and is numerically identical to the
  MNE route (~1e-15 relative error, pinned by a test).
- :meth:`~mne_rt.RTStream.compute_inv_operator` now also estimates and saves a
  **data covariance** (``*_desc-data_cov.fif``) and the **source space**
  (``*_src.fif``). The data covariance is what a beamformer adapts to and is a
  different quantity from the noise covariance; the source space is needed to
  map atlas labels onto source estimates and cannot be recovered from a
  beamformer afterwards. ``make_inverse=False`` skips the minimum-norm
  operator for beamformer-only sessions.
- :class:`~mne_rt.viz.NFPlot` now draws a live, toggleable dashed
  **threshold line** for the protocol driving each modality — fixed for
  :class:`~mne_rt.protocols.ThresholdProtocol`, adaptive (redrawn every
  push) for :class:`~mne_rt.protocols.ZScoreProtocol`.
- :class:`~mne_rt.viz.NFPlot` now shades a translucent green **reward
  span** over the time windows where the driving protocol is currently
  rewarding the subject, also independently toggleable. A 🟢 prefix marks
  reward-active updates in the status bar.
- :class:`~mne_rt.viz.EpochPlot` supports interactive **click-to-reject**
  bad-epoch marking: left-click a shaded epoch span to mark it bad
  (rendered in red), click again to restore it. Marked epochs are tracked
  via :attr:`~mne_rt.viz.EpochPlot.bad_epoch_ids` and
  :meth:`~mne_rt.viz.EpochPlot.is_epoch_bad`.
- CLI: ``--protocol {threshold,zscore}`` explicitly selects the reward
  protocol, with automatic inference from ``--threshold`` / ``--zscore-*``
  flags when omitted; new ``--zscore-min-std`` option avoids the default
  standard-deviation floor swamping small-magnitude features (e.g.
  ``sensor_power``).
- New :meth:`~mne_rt.RTStream.connect_to_array` connects a session to a
  plain in-memory numpy array instead of an LSL stream, driving the exact
  same :meth:`~mne_rt.RTStream.record_baseline` /
  :meth:`~mne_rt.RTStream.record_main` pipeline with no LSL networking or
  recorded file required — useful for offline analysis, unit tests, and
  demos. Backed by the new :class:`~mne_rt.ArrayStream`.
- New :class:`~mne_rt.RTDecode` wraps an :mod:`mne.decoding`
  (:class:`~mne.decoding.CSP` or :class:`~mne.decoding.Scaler` +
  :class:`~mne.decoding.Vectorizer`) + scikit-learn classifier pipeline for
  real-time single-trial decoding. Fit offline on labelled calibration
  epochs, then attach with :meth:`~mne_rt.RTStream.set_decoder` and query
  once per window as the new ``"decode"`` NF modality, alongside any other
  modality in :meth:`~mne_rt.RTStream.record_main`.

Bug fixes
^^^^^^^^^

- **A single bad channel broke the session, and silently corrupted
  connectivity.** ``Stream.get_data()`` defaults to ``exclude="bads"``, but
  ``rec_info`` keeps those channels, and nine places indexed the acquired array
  by position in ``rec_info["ch_names"]`` — the LMS reference channel, ORICA's
  channel count, the raw viewer, GEDAI's dimension, and every connectivity and
  source modality's channel lookup. One bad channel shifted all of them:
  :meth:`~mne_rt.RTStream.record_baseline` raised ``len(data) does not match
  len(info["ch_names"])`` before a session could start, and
  ``sensor_connectivity`` would have computed on the wrong channel pair. Those
  lookups now use the acquired array's own channel list. Bad channels are
  deliberately still listed in ``rec_info``, since the forward model and
  beamformer exclude them themselves and
  :class:`~mne_rt.preprocessing.RTMaxwellFilter` needs them marked to reconstruct them
  through the SSS expansion.
- ``instantaneous_phase`` and ``laterality_erd_ers`` had no entry in the
  display-scale table, so running either with ``show_nf_signal=True`` raised
  ``KeyError`` as soon as the first window was plotted. Both now have one, and
  an unknown name falls back to its base modality's scale rather than raising.
- OSC and LSL send failures in the neurofeedback loop were swallowed silently,
  so a session could run to completion delivering no feedback at all with no
  indication of why. The first failure of each is now logged.
- **Corrected several dependency lower bounds that were never satisfiable.**
  CI only ever installed the newest release of each dependency, so the minimum
  versions declared in ``pyproject.toml`` had never been tested. Installing
  them revealed four combinations that the metadata allowed but that fail on
  contact:

  * ``mne>=1.8`` → **1.9**: on 1.8, ``record_baseline()`` raises
    ``KeyError: 'type'`` when saving the baseline recording.
  * ``mne-connectivity>=0.7`` → **0.8**: ``spectral_connectivity_time`` gained
    ``"cohy"`` (how imaginary coherence is computed) only in 0.8, and native
    ``"imcoh"`` only in 0.9. On 0.7 both raise ``KeyError``.
  * ``nibabel>=5.0`` → **5.2**: 5.0 and 5.1 call ``np.sctypes``, removed in
    numpy 2.0, so importing mne-rt failed outright.
  * ``scikit-learn>=1.3`` → **1.4.2**: earlier versions import
    ``ComplexWarning`` from ``numpy.core.numeric``, also removed in numpy 2.0.

  The ``dev`` extra's ``pytest``/``pytest-cov`` are now lower-bounded too; with
  no bound at all a minimum-version resolution selected pytest 2.0.0 (2011),
  which does not build. A new **Minimum deps** CI job installs the oldest
  versions each bound allows, so these cannot drift back into fiction.
- **Bad channels broke every source-space window.** The cached source operator's
  columns follow the forward model's channels, which exclude ``info["bads"]`` and
  any channel without a digitised position, but it was applied to the full data
  window. One bad channel — routine in real recordings — therefore raised a shape
  error on every window, and a same-count reordering would have silently produced
  wrong ROI time courses. Channels are now selected and reordered to match the
  operator, as :func:`~mne.beamformer.apply_lcmv_raw` does internally.
- **``compute_inv_operator(volume_labels=[...])`` produced an unusable source
  space.** :func:`~mne.setup_volume_source_space` returns one source space *per
  label* unless ``single_volume=True``, while label extraction reads a single
  interpolator — so the ROI-restricted path documented as recommended yielded
  rows of the wrong length, or silently all-zero ones.
- A volume session with default modality parameters failed with
  ``FileNotFoundError: Volumetric atlas 'aparc' not found``: the config shipped
  ``atlas: "aparc"`` for every source modality, so the session's
  ``source_atlas`` was never consulted. The config now defaults to ``null``,
  meaning "use the session's".
- The data covariance was estimated from ``raw_baseline`` rather than from the
  recording the forward model was built from, so :func:`~mne.beamformer.make_lcmv`
  received an average-reference-projected ``info`` alongside an unprojected
  covariance.
- Cached source models are now discarded when a new baseline is recorded;
  previously a second :meth:`~mne_rt.RTStream.record_baseline` left
  :meth:`~mne_rt.RTStream.record_main` using the beamformer built from the
  *previous* baseline.
- A multi-label ROI containing a label with no source points was silently
  attenuated: label sizes were counted in atlas voxels, so an empty label still
  took a share of the weighting. Sizes are now counted in source points, and the
  "ROI contains no source points" warning fires as intended.
- **EEG source models were built without an average reference.** MNE requires
  an average reference for EEG source modelling —
  :func:`~mne.minimum_norm.apply_inverse_raw` rejects data without one, and
  :meth:`~mne_rt.RTStream.record_main` duly applies the projection to every
  analysis window — but the forward model, the covariances and the beamformer
  were all built from an ``info`` without it, so MNE warned on every baseline
  that the covariance was adversely affected and the whitener did not match
  the data it was applied to. The projection is now set before the covariances
  are estimated. This changes source-space values slightly; it is a
  correctness fix, not a cosmetic one.
- **Source-space modalities could never run.** ``source_power``,
  ``source_connectivity`` and ``source_graph`` read the inverse operator from
  ``visit_{self.visit}-inv.fif``, but ``self.visit`` was never assigned and
  :meth:`~mne_rt.RTStream.compute_inv_operator` writes a BIDS-style
  ``sub-<id>_ses-<session>_task-baseline_inv.fif``. All three raised
  ``AttributeError`` on first use. They now take the operator from the session
  (falling back to the correct filename on disk) and report an actionable error
  when no baseline has been recorded.
- **``method: "imcoh"`` was broken in every connectivity modality.**
  :func:`~mne_connectivity.spectral_connectivity_time` has no ``"imcoh"`` in its
  bivariate dispatch table and raised ``KeyError``. Imaginary coherence is now
  computed as the imaginary part of ``"cohy"`` — an exact identity — in
  ``sensor_connectivity``, ``connectivity_ratio`` and ``source_connectivity``.
  Connectivity results are read from the raveled output rather than
  ``get_data(output="dense")``, which allocates a real array and silently
  discards the imaginary part.
- **Theta-band connectivity was impossible at the default window.** ``n_cycles``
  was hard-coded to 5; a 5-cycle wavelet at 4 Hz spans 1.25 s and does not fit a
  1 s window. ``n_cycles`` is now configurable per modality and accepts
  ``"auto"`` to scale with ``winsize``; wavelets that cannot fit are rejected
  up front with a message naming the offending frequency.
- ``record_main(modality_params=...)`` raised ``ValueError: Unknown method`` for
  the documented ``{modality: {param: value}}`` form, and ``AttributeError`` for
  the flat form (it called ``.update()`` on list-valued parameters). Both forms
  now work, and unknown parameter names are reported against the modality.
- ``source_connectivity`` and ``source_graph`` read ``self.params`` on every
  window, but :meth:`~mne_rt.RTStream.record_main` leaves it holding the *last*
  prepared modality's parameters — so running them alongside another modality
  silently used the wrong frequency band, metric or graph weights. All
  parameters are now captured at prep time. Same fix for ``argmax_freq``.
- ``sensor_connectivity`` raised ``IndexError`` when given a single channel pair
  and silently ignored the third and subsequent pairs. Unknown channel names now
  raise a clear error naming them.
- Fixed a crash when closing one plot window (e.g. :class:`~mne_rt.viz.RawPlot`
  or :class:`~mne_rt.viz.TopomapPlot`) while other plot windows remained open.
- :func:`mne.datasets.eegbci.load_data` is now called with
  ``update_path=True`` in the motor-imagery example, avoiding an
  interactive prompt that hung non-interactive/CI gallery builds.
- Fixed :func:`~mne_rt.tools.compute_bandpower` always raising ``TypeError``
  with ``method="multitaper"`` due to an invalid ``axis`` argument passed to
  MNE's :func:`~mne.time_frequency.psd_array_multitaper`.
- Fixed :meth:`~mne_rt.RTStream.create_report` raising ``FileNotFoundError``
  when called without a prior :meth:`~mne_rt.RTStream.record_baseline` or
  :meth:`~mne_rt.RTStream.record_main` call, since the session's output
  directories were never created in that path.
