.. _viz-spectrogramplot:

SpectrogramPlot
===============

Power over time and frequency, scrolling. Watch a rhythm come and go.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         Each window's spectrum as a column, newest on the right, to watch bursts
         and changes of state as they happen.
       </p>
       <div class="viz-feature-grid">
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>dB, or change from baseline</strong>: blue lower, red higher</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>All channels, a region</strong>, or channels chosen on the scalp map</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>30 s to 5 min</strong> shown; frequency range and band set live</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Hover</strong> for the time, frequency and value</span>
         </div>
       </div>
       <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/SpectrogramPlot-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   nf.record_main(
       duration=300,
       modality="sensor_power",
       viewers=["nf", "spectrogram"],
       viewer_options={"spectrogram": {"relative": True, "span": 120}},
   )

A column per window: windows overlapping by half give one every half
window, with 1 Hz resolution for windows of a second or more.

See :class:`mne_rt.viz.SpectrogramPlot` for the full API reference.
