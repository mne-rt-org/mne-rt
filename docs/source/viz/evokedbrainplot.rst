.. _viz-evokedbrainplot:

EvokedBrainPlot
===============

Each condition's evoked response on the cortex, as epochs arrive. For ERP studies in source space.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         BrainPlot for <code>RTEpochs</code>: each condition's average goes through an
         inverse operator, exactly as <code>mne.minimum_norm.apply_inverse</code> would
         take it, and is drawn on fsaverage at a time of the epoch chosen with a
         slider, or played through.  The inverse becomes one matrix when the
         window opens (morphed to fsaverage from another subject), so a new epoch
         costs milliseconds.  It takes what the other epoch viewers take, epochs
         marked bad included.
       </p>
       <div class="viz-feature-grid">
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Per condition</strong> — one menu; a colour scale shared, so they compare</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Time of the epoch</strong> — slider, play, jump to the peak</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Parcel time courses</strong> — over the epoch, a cursor to drag through it</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Compare conditions</strong> — every condition's course in a parcel, dashed and dotted</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Exact</strong> — dSPM, sLORETA, eLORETA or MNE, as MNE computes them</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text">BrainPlot's surfaces, views, atlases, colour and video controls</span>
         </div>
       </div>
       <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/EvokedBrainPlot-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   inv = mne.minimum_norm.read_inverse_operator("sub-01-inv.fif")
   brain = EvokedBrainPlot(
       inv,
       ch_names=ch_names,
       sfreq=1000,
       tmin=-0.1,
       tmax=0.5,
       event_id={"left": 1, "right": 2},
       subjects_fs_dir="/path/to/subjects",  # with fsaverage and sub-01
   )
   brain.update(epochs, conditions)  # as the other epoch viewers
   brain.set_condition("right")
   brain.set_time(0.1)

See :class:`mne_rt.viz.EvokedBrainPlot` for the full API reference.
