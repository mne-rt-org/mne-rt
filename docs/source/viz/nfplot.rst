.. _viz-nfplot:

NFPlot
======

The features the participant is trained on, with their thresholds and rewards. The main window of a neurofeedback session.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         A scrolling dark-themed multi-channel NF feature monitor.
         One colour-coded trace per active neurofeedback modality is updated
         live as each analysis window completes.  The amplitude scale is
         adjustable on the fly and each modality gets a distinct hue for
         instant visual separation.  When a reward protocol is active,
         its current threshold (fixed or adaptive) is overlaid as a
         dashed horizontal line, and windows where the subject is
         currently being rewarded are washed in a translucent green
         span behind the trace.
       </p>
       <div class="viz-feature-grid">
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>One trace per modality</strong> — colour-coded scrolling lines</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>÷2 / ×2 scale buttons</strong> with live µV readout</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Configurable time window</strong> — 5 s to 60 s</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Live threshold line</strong> — fixed or adaptive, toggleable</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Reward-on span</strong> — scrolling green wash, toggleable</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Pause / Resume</strong> and screenshot export</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Session history</strong>: reward rate, threshold, and this run beside the earlier ones</span>
         </div>
       </div>
       <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/NFPlot-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   nf_plot = NFPlot(
       modalities=["alpha", "beta", "gamma"],
       scales_dict={"alpha": 1e-12, "beta": 1e-12, "gamma": 1e-12},
       sfreq=30,
   )
   nf_plot.show()
   # inside the acquisition loop:
   nf_plot.push([alpha_val, beta_val, gamma_val])
   # with a per-modality threshold line (None = no line for that modality):
   nf_plot.push([alpha_val, beta_val, gamma_val], thresholds=[alpha_thr, None, None])
   # once per analysed window, for the history under the traces:
   nf_plot.add_window([alpha_rewarded, None, None], thresholds=[alpha_thr, None, None])
   # with reward spans too (True/False = reward on/off, None = no protocol):
   nf_plot.push(
       [alpha_val, beta_val, gamma_val],
       thresholds=[alpha_thr, None, None],
       rewards=[alpha_rewarded, None, None],
   )

:meth:`~mne_rt.RTStream.record_main` drives
``push(..., thresholds=..., rewards=...)`` automatically from each
modality's protocol — see :doc:`/protocols`.
See :class:`mne_rt.viz.NFPlot` for the full API reference.
