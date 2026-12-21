.. _viz-sessionreplay:

SessionReplay
=============

Scrub through a saved session: raw signal, features, rewards and markers. For debriefing and teaching.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         After the session, for debriefing and teaching: the raw signal, the
         features, their rewards and the events, all at the same moment.
       </p>
       <div class="viz-feature-grid">
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Raw signal</strong> up to the cursor, channels chosen on the scalp, scaled with + and −</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Each feature</strong> with its threshold and rewarded windows</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Quality</strong>: SNR, artifact and rejected windows, channels found bad</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Click to jump</strong>, wheel to zoom, play at 0.5x to 8x, step by window</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Sent to the display</strong>: each value as a bar against its threshold, none where nothing was sent</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Debrief notes</strong> and marks, saved in the session's file</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Export a clip</strong> as MP4 or GIF, for talks and teaching</span>
         </div>
       </div>
       <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/SessionReplay-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   nf.record_main(duration=300, modality="sensor_power", save=("raw",))

   from mne_rt.viz import SessionReplay

   replay = SessionReplay(nf.subject_dir / "beh" / "sub-01_ses-01_task-neurofeedback_beh.json")
   replay.show()

Or from a terminal: ``mne-rt replay <path to the _beh.json>``. The raw
signal is shown when the session saved it (``save=("raw",)``), and the
quality rows when it tracked them (``track=``). The status bar reads out
the window under the cursor; *Analyse window* opens its spectrum, against
the baseline's, and its topomap, following the cursor. Beside the
features, the values sent to the participant's display (on OSC or LSL) for
that window, and the debrief notes: each added at the cursor and saved in
the session's file under ``"debrief"``, apart from the operator's. Space
plays or pauses, the arrow keys step one window, ``+`` and ``-`` scale the
raw signal; a double click shows the whole session again.

*Export clip* writes the part of the session in view as an MP4 or a GIF,
at the chosen speed; :meth:`~mne_rt.viz.SessionReplay.export` and
``mne-rt replay <file> --export clip.mp4`` choose the span.

Several runs compare in :doc:`runcomparison`.

See :class:`mne_rt.viz.SessionReplay` for the full API reference.
