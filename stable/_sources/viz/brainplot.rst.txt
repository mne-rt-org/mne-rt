.. _viz-brainplot:

BrainPlot
=========

Source activity on the cortex, live. For feedback in source space.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         Interactive 3-D cortical surface rendered with PyVista, with colour-mapped
         source-space activity that updates live as new NF windows arrive.
         Hemisphere toggles, surface switching, atlas parcels whose activity a
         click follows over time, and a full set of view presets make it the most
         feature-rich display in the suite.  Video recording (MP4) is built in.
       </p>
       <div class="viz-feature-grid">
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Live colour map</strong> — EMA-smoothed source-space activity</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Hemisphere toggles</strong> — left / right / both</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Surface modes</strong> — inflated, pial, white, sphere, flat, and an unfold slider from folded to inflated to flat</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Parcellation borders</strong> — Desikan-Killiany or Destrieux, smooth on every surface</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Parcel time courses</strong> — click a parcel to follow its mean or peak, below the brain</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Display modes</strong> — Alpha, Beta, Theta, Gamma, SMR, custom band</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>5 view presets</strong> — lateral L/R, dorsal, frontal, ventral + key bindings</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text">Colormap, opacity, threshold, clim, background controls</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Video recording</strong> — MP4 export via imageio-ffmpeg</span>
         </div>
       </div>
       <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/BrainPlot-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   brain = BrainPlot(
       subjects_fs_dir="/path/to/freesurfer",
       surf="inflated",
       clim=[0, 0.6],
       display_smoothing=0.3,
   )
   brain.set_band((8, 13))  # what record_main computes: alpha power
   brain.update(stc)        # one frame of an fsaverage SourceEstimate

   brain.set_parcellation("aparc")      # or click a parcel on the brain
   brain.select_parcel("precentral-lh")
   times, values = brain.parcel_time_courses()

See :class:`mne_rt.viz.BrainPlot` for the full API reference.
