.. _viz-topomapplot:

TopomapPlot
===========

Band power over the scalp, live. See where a rhythm is and whether it moves.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         Live scalp topographic map that displays the spatial distribution of
         per-band power in real time.  Built on MNE-Python's matplotlib pipeline
         with a Qt canvas, it refreshes continuously as new data windows arrive.
         Electrode positions are overlaid and a custom frequency range can be
         typed directly into the sidebar without restarting.
       </p>
       <div class="viz-feature-grid">
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Per-band power</strong> — interpolated scalp colour map</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Built-in bands</strong> — delta, theta, alpha, beta, gamma</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Custom frequency range</strong> — set any lo–hi Hz in the sidebar</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Electrode overlay</strong> — sensor positions on the scalp map</span>
         </div>
       </div>
     <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/TopomapPlot-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   tmap = TopomapPlot(
       info=raw_info,
       sfreq=1000,
       frange=(8, 13),       # start with the alpha band
   )
   tmap.show()
   tmap.push(data_window)    # shape (n_channels, n_samples)

See :class:`mne_rt.viz.TopomapPlot` for the full API reference.
