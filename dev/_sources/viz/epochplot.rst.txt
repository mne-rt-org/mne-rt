.. _viz-epochplot:

EpochPlot
=========

The signal with its triggers and epochs. Check that events arrive and epochs are cut where they should be.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         Same dark-themed scrolling display as RawPlot, extended with visual
         epoch markers.  Each stimulus event (<code>push_trigger</code>) draws three
         overlays in a per-condition colour: a <strong>solid vertical line</strong>
         at t&nbsp;=&nbsp;0, a <strong>semi-transparent shaded band</strong> spanning
         [tmin, tmax], and <strong>dashed boundary lines</strong> at the epoch edges.
         The epoch window is adjustable live without stopping the stream.
         Event colours are distinct (green, cyan, yellow, …).
       </p>
       <div class="viz-feature-grid">
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Trigger line</strong> — solid vertical at t = 0 per condition</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Epoch band</strong> — semi-transparent [tmin, tmax] shading</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Live tmin / tmax</strong> spinboxes — adjust without restarting</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Per-condition colour legend</strong> from event_id mapping</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text">Time window options: 2, 5, 10, 20 seconds</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Left-click</strong> an epoch's shaded band → mark it bad (red); click again to unmark</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text">Dashed boundary lines · Pause / Resume · Clear · Screenshot</span>
         </div>
       </div>
       <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/EpochPlot-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   ep = EpochPlot(
       ch_names=info["ch_names"],
       sfreq=1000,
       event_id={"target": 1, "standard": 2},
       tmin=-0.1,
       tmax=0.5,
   )
   ep.show()
   ep.push(chunk)       # continuous data — shape (n_ch, n_samples)
   ep.push_trigger(1)   # mark event code 1 at the current position
   ...
   ep.bad_epoch_ids     # -> [2, 5]  (ids the user marked bad by clicking)

See :class:`mne_rt.viz.EpochPlot` for the full API reference.
