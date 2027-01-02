.. _viz-butterflyplot:

ButterflyPlot
=============

Every channel's evoked response, per condition. See an ERP build up as trials arrive.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         All channels overlaid in a single panel per condition, coloured by scalp
         region:
         <span style="color:#58a6ff;">blue (frontal)</span> →
         <span style="color:#4dd0e1;">cyan</span> →
         <span style="color:#66bb6a;">green</span> →
         <span style="color:#ffb74d;">amber</span> →
         <span style="color:#ef5350;">red (occipital)</span>.
         The gradient makes spatial ERP patterns instantly readable and outlier
         channels visually obvious without any manual channel selection.
       </p>
       <div class="viz-feature-grid">
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>One panel per condition</strong> — all channels overlaid</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Region gradient</strong> — frontal blue → occipital red</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Trial counts</strong> — shown per condition panel header</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text">Y-scale, time window, line width, grid, export PNG</span>
         </div>
       </div>
       <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/ButterflyPlot-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   butt = ButterflyPlot(
       ch_names=ch_names,
       sfreq=1000,
       tmin=-0.1,
       tmax=0.5,
       event_id={"left": 1, "right": 2},
       montage="easycap-M1",
   )
   butt.update(epochs, conditions)

See :class:`mne_rt.viz.ButterflyPlot` for the full API reference.
