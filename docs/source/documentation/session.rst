.. _how-a-session-runs:

How a session runs
==================

What :meth:`~mne_rt.RTStream.record_main` does, from the call to the saved
files. The rule behind each step: whatever can be computed before the session
is, so that each :term:`window` costs little and always about the same; and
what cannot be computed exactly in time is refused, not approximated.

Before the first window
-----------------------

A session usually starts with a :term:`baseline`
(:meth:`~mne_rt.RTStream.record_baseline`), and, for the artifact corrections
that learn from clean data, a fit on it: :meth:`~mne_rt.RTStream.fit_asr`,
:meth:`~mne_rt.RTStream.fit_gedai`, and
:meth:`~mne_rt.RTStream.get_blink_template` for ORICA and single-band GEDAI.
``track={"bad_windows": True}`` fits its Riemannian potato on the baseline
too. Maxwell filtering needs no baseline: :meth:`~mne_rt.RTStream.fit_maxwell`
computes it from the sensors' geometry.

:meth:`~mne_rt.RTStream.record_main` then checks everything it was given,
before it opens a window or starts a thread, so a mistake stops the session
before it begins rather than on its first window:

- each :term:`modality`'s :attr:`~mne_rt.Modality.needs` (a baseline, a
  :term:`marker stream`), with an error saying what to call first;
- each :term:`protocol` and the modality or :term:`condition` it is keyed by;
- the artifact correction's fit.

Each modality is then prepared once (:meth:`~mne_rt.Modality.prepare`), with a
:class:`~mne_rt.SessionContext` describing the session: the sampling rate, the
channels, the window's length in samples, the stream (and through it the
baseline). Whatever does not depend on the window's data is computed here: a
source modality's inverse operator, reduced to one matrix from the channels to
its regions; a spectral modality's check that its band holds at least one
frequency bin at this window length; the options a method is given
(``method_kw``), tried on noise so that an option the method would refuse
fails now.

.. _session-two-threads:

Two threads
-----------

The session runs on two threads, so that drawing does not delay the feedback:

- the **acquisition thread** reads each window and does everything in
  :ref:`one window <session-one-window>`, below. The modalities run in
  parallel in a pool of threads, one each;
- the **main thread** runs Qt: the viewers refresh from timers and read what
  the acquisition thread put in their queues. A viewer that falls behind skips
  frames; the acquisition thread never waits for it.

One exception: the brain viewer's source values are computed in the
modalities' pool, so with ``viewers="brain"`` a window's features can wait for
the previous window's brain values.

.. _session-one-window:

One window
----------

Every :term:`hop`, half a window, the acquisition thread does the following,
in this order:

1. **Wait** half a window after the last one ended, passing new samples to the
   raw viewer and reading the marker stream meanwhile.
2. **Read** the newest ``winsize`` seconds. With ``winsize`` longer than the
   stream's buffer, the window is short: it is dropped, with a warning. Before
   the buffer has filled (a run started right after connecting, with no
   baseline), the window's start is zeros: it is computed all the same, and
   saved with no onset while its last sample has no timestamp. Multiband
   GEDAI is the exception: it skips windows, silently, until it holds a
   whole cleaned one (step 5).
3. **Label** it: its condition is the newest marker at or before its last
   sample. The :term:`gate` and the operator's pause decide whether its
   feedback is given.
4. **Check its quality**: bad channels (``track={"bad_channels": ...}``),
   the artifact rate, and whether the Riemannian potato rejects it, on the
   uncorrected data the detectors were fitted on.
5. **Correct its artifacts** (``artifact_correction=``). Multiband GEDAI
   cleans every sample once, as it arrives, so it runs right after the read
   and hands back a delayed window: step 4 checks that window's uncorrected
   samples, and step 5 passes on its cleaned version. Until it has cleaned a
   whole window, there is none, and the window is skipped.
6. **Compute the features**: each modality's value, in parallel.
7. **Normalise and smooth** each value: the z-score once its warm-up is over
   (:term:`normalisation`), then the exponential moving average
   (:term:`signal smoothing`). A value that is not finite is saved as n/a and
   kept out of both, and out of the protocol: folded into their state, one
   NaN would make every later value NaN.
8. **Combine** them, with a :term:`combiner`.
9. **Judge** each value with its protocol, or the protocol of the window's
   condition, if the feedback is on and the value's z-score warm-up is over
   (with ``normalize``). The combined value is judged once every part is
   normalised and the combiner has warmed up.
10. **Send** the values to each :term:`feedback sender`, if the feedback is
    on, and to the NF window (as a gap while paused).
11. **Record** the window: from here it is in the session's data, whatever
    happens next. The topomap, PSD, spectrogram and brain viewers get it last.

A window the potato rejects is still recorded, with its raw data, and still
reaches the topomap, PSD, spectrogram and brain viewers; but its features are
not computed (each is saved as n/a), nothing is judged or sent, and the NF
window gets nothing for it.

Clocks
------

A window's time is the stream's timestamp of its last sample, and its onset is
counted back from there; :attr:`~mne_rt.RTStream.window_onsets` keeps them.
Each hop is counted from the end of the previous window, so the onsets are not
exactly a multiple of the hop apart: use the saved onsets, not the window's
index times the hop.

``record_main(estimate_delays=True)`` measures the :term:`latency`, from a
window's newest sample to its outputs having been sent. That needs the
samples' timestamps on this machine's clock: an array stream, the mock player,
or an LSL stream connected with clocksync (``processing_flags="all"``). On
another clock it is not measured, with a warning, rather than guessed.
:doc:`/latency` has the numbers.

The end of a run
----------------

The run ends after ``duration`` seconds, when the operator ends it, or on an
error. The acquisition thread is stopped and the session saved
(:meth:`~mne_rt.RTStream.save`). If the thread does not stop within 10 s, the
session is saved up to its last whole window without it, and
:meth:`~mne_rt.RTStream.record_main` then raises a :class:`RuntimeError`.

An error in a window ends the run: the protocols that judged the window undo
it, as it is not recorded; the session is saved, and the error is raised
again. Four failures are only logged, and the run goes on:

- a :term:`modality` of your own (a subclass of :class:`~mne_rt.Modality`,
  not of a built-in one): the window is saved as n/a;
- a :term:`combiner`'s ``combine()``: the combined value is saved as 0.0;
- a :term:`feedback sender`: the run goes on without it, the first failure
  logged;
- the raw and brain viewers' feeds: the viewer misses the window.

A :term:`protocol` of your own whose ``evaluate()`` raises ends the run, as
any other error does.

A protocol of your own that cannot undo a failed window says so in the log.
In a session without viewers, Ctrl-C does the same: what was recorded is saved,
then the interrupt goes on. With viewers open, end the run from the operator
panel or by closing the windows.

Refused, not approximated
-------------------------

What cannot be computed exactly in time stops the session before it starts,
with an error saying why:

- a band with no frequency bin at the window's length: lengthen the window,
  or widen the band;
- an option the spectral or connectivity method would ignore, or one that
  does not fit the window, such as a Welch segment longer than it;
- a phase measure on a free-orientation source estimate, which has no phase;
- a protocol keyed by a modality's base name while the modality runs under
  an :term:`instance label`, even one: the key would name every instance, and
  a protocol keeps state, so one cannot judge two series. Key each instance
  by its full name, with its own protocol object; the same object under two
  instances' names is not refused yet;
- a modality whose needs are not met.

A source model without the one-matrix path (a free-orientation minimum-norm
estimate, say) still gives exact values, but runs a full source estimate on
every window, about a hundred times slower: it warns.
:attr:`SourceModel.supports_kernel <mne_rt.SourceModel.supports_kernel>` says
which models avoid it: an LCMV beamformer with a fixed orientation, or a
minimum-norm estimate with ``pick_ori="normal"``.
