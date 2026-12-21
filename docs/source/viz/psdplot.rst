.. _viz-psdplot:

PSDPlot
========

The power spectrum of each channel, on a scalp map, against the baseline's. Check that the band you train is there.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         Each window's power spectrum, smoothed across windows, drawn over the
         baseline's, so a change in the feedback band shows against where it started.
       </p>
       <div class="viz-feature-grid">
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Scalp map</strong>: each clicked channel a curve of its own, in its dot's colour</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Range, band and smoothing</strong> set in the panel; drag the band's edges</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Average</strong> over all channels or a region</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Baseline</strong> dashed, or power relative to it in dB; each curve's peak read out</span>
         </div>
       </div>
       <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/PSDPlot-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   nf.record_main(duration=300, modality="sensor_power", viewers=["nf", "psd"])

   # or on its own
   psd = PSDPlot(info, band=(8, 13), channels=["O1", "O2"])
   psd.set_baseline(baseline_data)   # shape (n_channels, n_samples)
   psd.show()
   psd.push(data_window)

See :class:`mne_rt.viz.PSDPlot` for the full API reference.
