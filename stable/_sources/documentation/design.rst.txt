.. _design:

Design
======

The rules MNE-RT is built by. They explain much of what it does, and what it
refuses to do.

Real time first
---------------

A session cannot wait. So whatever can be computed before it is: on the
:term:`baseline`, or in each :term:`modality`'s :term:`prepare`. An inverse
operator becomes one matrix, a filter is designed once, an option is tried on
noise. What is left for each :term:`window` costs little and always about the
same.

What cannot be computed exactly in time is refused, with an error saying why,
before the session starts: a band too narrow for the window, an option a
method would ignore, a phase measure on an estimate that has no phase. A
value that looks right but is not is worse for a participant than no session.
:doc:`session` describes, step by step, where each rule applies.

Nothing blocks the feedback
---------------------------

The windows are computed on their own thread. The viewers draw on the main
thread, from queues, and skip frames when they fall behind; a failing viewer
or feedback sender is logged, and the session goes on. The brain viewer is,
for now, the exception: see :ref:`the two threads <session-two-threads>`.

MNE's names and objects
-----------------------

MNE-RT reads and writes MNE's objects (:class:`mne.Info`, :class:`mne.io.Raw`,
:class:`mne.Epochs`, inverse operators, forward models) and follows MNE's
layout and names: :mod:`mne_rt.preprocessing`, :mod:`mne_rt.io`,
:mod:`mne_rt.simulation`, :mod:`mne_rt.viz`; ``picks``, ``method_kw``,
``verbose``. What you know from MNE-Python carries over, and a recording made
with MNE-RT opens in MNE.

Maintained implementations, not our own
---------------------------------------

Where an algorithm has a maintained implementation, MNE-RT calls it: MNE for
spectra and inverse solutions, MNE-Connectivity for connectivity, MNE-LSL for
the streams, scikit-learn and pyRiemann for decoding and bad windows, the
authors' packages for GEDAI and the 1/f fit. Its own code is for what has to
be causal, window by window, and no package does so.

Qt is optional
--------------

``import mne_rt`` works without a Qt binding. The live viewers need one, and
load only when opened; a session can run with none (``viewers=[]``), and the
:class:`~mne_rt.viz.SessionMonitor` shows one in a browser.

Sessions are data
-----------------

Every :term:`run` is saved under BIDS names, with each window's values, the
thresholds it was judged against and the rewards, so a session can be looked
back on (:class:`~mne_rt.viz.SessionReplay`), compared with another and
analysed offline, in MNE or anything that reads BIDS. With ``save="raw"`` the
recording is kept too, to run it again (:meth:`~mne_rt.RTStream.replay`);
give each run its ``run=``, or the next one overwrites its files.

Changes are announced
---------------------

A function, class or parameter that moves or is renamed keeps working for at
least one release, with a warning saying what to use instead and, where it is
decided, the release it goes in. Other changes, to a signature, a default or
an output, take effect in the release that makes them, and are listed under
its API changes. Every change a user would notice is in
:doc:`/whats_new`.

Tested without hardware
-----------------------

Every test, tutorial and example runs without an amplifier: on arrays played
as a stream, simulated recordings (:mod:`mne_rt.simulation`), or a recording
played back over LSL.
