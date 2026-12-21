.. _viz-tfrplot:

TFRPlot
========

Time-frequency power per condition. Event-related changes in a rhythm, such as ERD and ERS.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         Morlet wavelet TFR heatmaps arranged in a (channels × conditions) grid.
         Two modes: <em>induced</em> (average of per-epoch TFR) and
         <em>evoked</em> (TFR of the trial average).
         Colour limits are shared across conditions for direct comparison.
         Channels are selected via a clickable sidebar topomap — the same
         click-to-inspect paradigm used in CompareEvoked.
       </p>
       <div class="viz-feature-grid">
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Induced vs Evoked</strong> mode toggle</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Click-to-select</strong> channels via sidebar topomap</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>dB baseline</strong> correction or raw power display</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Shared colour scale</strong> across all conditions</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Colormaps</strong> — Hot, RdBu, Viridis, Plasma, Turbo, Greys</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text">Manual vmin / vmax or auto percentile limits</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text">Frequency range sliders · export PNG</span>
         </div>
       </div>
       <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/TFRPlot-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   import numpy as np
   tfr = TFRPlot(
       ch_names=ch_names,
       sfreq=1000,
       tmin=-0.1,
       tmax=0.5,
       freqs=np.arange(4, 40),
       event_id={"left": 1, "right": 2},
       montage="easycap-M1",
   )
   tfr.update(epochs, conditions)

See :class:`mne_rt.viz.TFRPlot` for the full API reference.
