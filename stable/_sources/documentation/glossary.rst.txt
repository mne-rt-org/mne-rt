.. _glossary:

Glossary
========

The words this documentation uses for the parts of a session.

.. glossary::
   :sorted:

   baseline
      A rest recording made before the feedback, with
      :meth:`~mne_rt.RTStream.record_baseline`. Some :term:`modalities
      <modality>` measure each window against it (``erd_ers``,
      ``laterality_erd_ers``, ``individual_peak_power``, ``argmax_freq``) and
      refuse to start without one.

   block
      One :term:`run` in a sequence given to :meth:`~mne_rt.RTStream.run_blocks`,
      with a rest between blocks, in which nothing is recorded or fed back.

   calibration
      A recording of cued trials, made with
      :meth:`~mne_rt.RTStream.record_calibration`, from which a :term:`decoder`
      is fitted before the session. See :doc:`/decoding`.

   combiner
      A :class:`~mne_rt.combiners.FeatureCombiner` that reduces the values of
      several modalities to one, once per window. The result is fed back and
      saved as one more trace.

   condition
      What the participant is asked to do at a given moment, as the
      :term:`marker stream` labels it: rest, imagine the left hand, and so on.
      A :term:`protocol` can be given per condition, and the :term:`gate`
      restricts feedback to some of them.

   decoder
      A classifier fitted on :term:`calibration` trials
      (:class:`~mne_rt.RTDecode`). As the ``decode`` modality, it gives a
      class probability every window, which is fed back as any other value.

   feedback sender
      What sends each window's values out of MNE-RT, to the program that shows
      them to the participant: :class:`~mne_rt.FeedbackSender`, over
      :term:`OSC` or :term:`LSL`.

   gate
      ``record_main(gate_conditions=...)``: feedback only in windows whose
      :term:`condition` is one of those listed. Outside the gate the features
      are still computed and saved, but nothing is judged or sent; the NF
      window (``viewers="nf"``) still shows them.

   hop
      The time from one window to the next: half a :term:`window`, so two
      windows in a row share half their samples.

   instance label
      A name after an ``@`` in a modality's name, as in
      ``"source_connectivity@theta"``, so the same modality can run several
      times with different parameters in one session.

   latency
      The time from a sample leaving the amplifier to the feedback computed on
      it leaving MNE-RT. Every session can measure it; see :doc:`/latency`.

   LSL
      The Lab Streaming Layer, through which MNE-RT receives the amplifier's
      data and the :term:`marker stream`, and can send feedback.

   marker stream
      A stream of events, such as the cues of a task, attached with
      :meth:`~mne_rt.RTStream.connect_marker_stream`. It labels each window's
      :term:`condition`.

   modality
      What is computed from each window and fed back: band power, a ratio,
      connectivity, a decoder's probability, and so on. Each is a
      :class:`~mne_rt.Modality`; the built-in ones are listed in
      :ref:`modalities <modalities>`.

   normalisation
      ``record_main(normalize=True)``: each value is turned into a z-score
      against the first windows of the run, so values in different units can
      be compared and combined.

   OSC
      Open Sound Control, a network protocol that programs such as game
      engines or Max/MSP read, over which feedback can be sent.

   prepare
      What a :term:`modality` does once, before the first window:
      everything that does not depend on the window's data (filters, inverse
      operators, templates), so that each window costs little and always the
      same.

   protocol
      The rule that judges each window's value a success or not, and may
      adapt its threshold as the session goes: a fixed threshold, a
      percentile, a staircase... See :doc:`/protocols`.

   replay
      Two things. :meth:`~mne_rt.RTStream.replay` plays a saved recording as
      if it came from an amplifier and runs :meth:`~mne_rt.RTStream.record_main`
      on it again, possibly with other parameters; pass ``run=`` so its files
      do not overwrite the first run's.
      :class:`~mne_rt.viz.SessionReplay` goes through what a saved session
      computed and sent, window by window, without computing anything again.

   reward
      A window the :term:`protocol` judged a success: what the participant
      is trained to produce more of.

   run
      One call of :meth:`~mne_rt.RTStream.record_main`: a stretch of
      feedback, saved as one BIDS run when given ``run=`` (as
      :meth:`~mne_rt.RTStream.run_blocks` does); without it, runs of the same
      session overwrite each other's files.

   session
      A participant's visit: a :term:`baseline` and one or more
      :term:`runs <run>`, saved together.

   sham
      Feedback that does not follow the participant's own brain activity,
      for a control group or control windows: :class:`~mne_rt.protocols.ShamProtocol`
      replaces some windows' rewards with earlier ones.

   signal smoothing
      ``record_main(signal_smoothing=...)``: an exponential moving average of
      each value before it is judged and shown, so the feedback does not
      jump from window to window.

   source space
      The brain's surface rather than the scalp's electrodes: modalities such
      as ``source_power`` estimate activity in brain regions from the sensors,
      through an inverse operator computed once, before the session.

   transfer run
      A run without feedback, to see whether what was trained holds when the
      participant no longer sees it: nothing is sent (no :term:`feedback
      sender`, or the :term:`gate` closed), the NF window is not opened or
      not on the participant's screen (it shows every value, gate or not),
      and no :term:`protocol` judges the feature, which the report then
      marks "(no feedback)". Not to be confused
      with :class:`~mne_rt.protocols.TransferProtocol`, which carries a
      previous session's statistics into a protocol that does give feedback.

   window
      The most recent stretch of data each value is computed on,
      ``record_main(winsize=...)`` seconds long (one second by default).
