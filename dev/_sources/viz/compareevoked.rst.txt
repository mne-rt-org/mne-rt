.. _viz-compareevoked:

CompareEvoked
=============

Conditions overlaid on chosen channels, with their peaks. Compare conditions during the session.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         Large individual plots per electrode with all conditions overlaid,
         ±1 SEM shading, and a scatter dot marking the peak latency in the
         post-stimulus window.  Channels are selected by clicking on a
         clickable mini scalp-topomap in the sidebar — making it trivially
         easy to drill into any electrode without hunting through a list.
       </p>
       <div class="viz-feature-grid">
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Click-to-select</strong> channels via sidebar topomap</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>±1 SEM shading</strong> per condition</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Peak-latency markers</strong> — auto-detected in post-stimulus window</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text">Visible ms and amplitude axes with gridlines</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text">Y-scale, SEM and peak toggles, export PNG</span>
         </div>
       </div>
       <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/CompareEvoked-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   cmp = CompareEvoked(
       ch_names=ch_names,
       sfreq=1000,
       tmin=-0.1,
       tmax=0.5,
       event_id={"left": 1, "right": 2},
       montage="easycap-M1",
   )
   cmp.update(epochs, conditions)

See :class:`mne_rt.viz.CompareEvoked` for the full API reference.
