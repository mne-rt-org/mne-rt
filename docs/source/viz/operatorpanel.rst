.. _viz-operatorpanel:

OperatorPanel
=============

The experimenter's window: session state, signal quality, pause, marks and notes. Keep it open during every session.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         Beside the viewers, for the person running the session: what it is doing,
         whether the signal is good, and the controls to act on it.
       </p>
       <div class="viz-feature-grid">
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Clock and state</strong>, windows, markers, condition, time paused</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Feedback</strong>: each value, its threshold and recent reward rate</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Signal quality</strong> per channel, and the channels bad in most recent windows</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Pause, mark, note, end</strong>, saved with the session; one-click marks on keys 1 to 9</span>
         </div>
       </div>
       <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/OperatorPanel-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   nf.record_main(
       duration=300,
       modality="sensor_power",
       viewers=["nf", "operator"],
       viewer_options={"operator": {"marks": ["blink", "movement", "talking"]}},
   )
   nf.operator_events   # [(time, "pause" | "resume" | "mark" | "note" | "end", text), ...]

Pausing withholds the feedback: windows are still recorded, with a
``paused`` column, but nothing is sent or rewarded, and NFPlot shows
"Feedback paused". Closing the panel resumes the feedback. Ending the
session saves it as usual and, under :meth:`~mne_rt.RTStream.run_blocks`,
ends the remaining blocks too. Shortcuts: ``P`` pauses or resumes, ``M``
marks an event with the typed label, ``1`` to ``9`` with the presets.

See :class:`mne_rt.viz.OperatorPanel` for the full API reference.
