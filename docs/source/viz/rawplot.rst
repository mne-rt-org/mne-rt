.. _viz-rawplot:

RawPlot
========

The raw traces, scrolling. Check the signal before and during a session: bad channels, artifacts, filters.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         Dark-themed multi-channel raw signal display.  All channels are stacked
         vertically with colour-coded traces and channel-name Y-axis labels,
         modelled on the standard M/EEG browser layout.
         All signal processing is applied <em>from now</em>: enabling a filter
         or re-reference leaves existing buffer data intact and processes only
         newly incoming chunks.  A built-in Riemannian Potato detector can
         automatically flag artefacted segments in real time.
       </p>
       <div class="viz-feature-grid">
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Left-click</strong> Y-axis label → toggle bad channel (greyed trace)</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Double-click</strong> signal area → mark bad-segment start / end</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Online filter</strong> — HP / LP / band-pass / notch (causal SOS)</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Re-reference</strong> — Average, Mastoid (TP9/TP10), any single channel</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Artifact correction</strong> — LMS, ASR, GEDAI, ORICA, Maxwell SSS</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Riemannian Potato</strong> — automatic bad-segment detection (pyriemann)</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>SSP projector</strong> checkbox when <code>info</code> is provided</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Export</strong> bad segments via <code>raw_plot.to_annotations()</code></span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text">Vertical scrollbar + mouse-wheel channel paging</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text">÷2 / ×2 amplitude scale · DC-removal toggle</span>
         </div>
       </div>
       <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/RawPlot-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   raw_plot = RawPlot(
       ch_names=info["ch_names"],
       sfreq=1000,
       info=info,       # enables SSP projector checkbox
   )
   raw_plot.show()
   # background acquisition thread:
   raw_plot.push(chunk)   # shape (n_channels, n_samples)

See :class:`mne_rt.viz.RawPlot` for the full API reference.
