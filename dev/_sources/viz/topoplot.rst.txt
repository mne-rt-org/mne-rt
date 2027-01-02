.. _viz-topoplot:

TopoPlot
========

The evoked response at each electrode, on the scalp layout. See where it appears.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         One mini plot per electrode placed at its true 2-D scalp position
         (from <code>mne.channels.find_layout</code>).  Condition averages
         with ±1 SEM shading re-render after every accepted trial, giving an
         instant whole-brain view of the evolving ERP.
         Re-referencing, smoothing, and y-scale are all adjustable from the sidebar.
       </p>
       <div class="viz-feature-grid">
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Scalp-layout grid</strong> — true electrode positions (EEG &amp; MEG)</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>±1 SEM shading</strong> per condition, updates every trial</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Re-reference</strong> — None / Average / Mastoids</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Unit-aware</strong> — µV, fT, fT/cm auto-detected</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text">Stimulus-time marker · channel labels · export PNG</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text">Y-scale, line width, smoothing, background colour controls</span>
         </div>
       </div>
       <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/TopoPlot-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   topo = TopoPlot(
       ch_names=ch_names,
       sfreq=1000,
       tmin=-0.1,
       tmax=0.5,
       event_id={"left": 1, "right": 2},
       montage="easycap-M1",
   )
   topo.update(epochs, conditions)   # call after each accepted trial

See :class:`mne_rt.viz.TopoPlot` for the full API reference.
