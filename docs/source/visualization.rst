.. _visualization:

Visualisation
=============

Multiple purpose-built live display windows — each dark-themed, Qt-native,
and fully thread-safe. Push data from a background acquisition thread; 
all rendering happens on the main Qt thread via an internal 30 Hz timer.

.. tabs::

   .. tab:: RawPlot

      .. raw:: html

         <div class="viz-tab-card">
           <div class="viz-tab-header">
             <div class="viz-tab-title-row">
               <h3 class="viz-tab-title">RawPlot</h3>
             </div>
             <p class="viz-tab-subtitle">Multi-channel scrolling M/EEG raw signal viewer</p>
           </div>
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

   .. tab:: EpochPlot

      .. raw:: html

         <div class="viz-tab-card">
           <div class="viz-tab-header">
             <div class="viz-tab-title-row">
               <h3 class="viz-tab-title">EpochPlot</h3>
             </div>
             <p class="viz-tab-subtitle">Scrolling viewer with live epoch and trigger overlays</p>
           </div>
           <div class="viz-tab-body">
             <p class="viz-tab-desc">
               Same dark-themed scrolling display as RawPlot, extended with visual
               epoch markers.  Each stimulus event (<code>push_trigger</code>) draws three
               overlays in a per-condition colour: a <strong>solid vertical line</strong>
               at t&nbsp;=&nbsp;0, a <strong>semi-transparent shaded band</strong> spanning
               [tmin, tmax], and <strong>dashed boundary lines</strong> at the epoch edges.
               The epoch window is adjustable live without stopping the stream.
               Event colours are distinct (green, cyan, yellow, …).
             </p>
             <div class="viz-feature-grid">
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Trigger line</strong> — solid vertical at t = 0 per condition</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Epoch band</strong> — semi-transparent [tmin, tmax] shading</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Live tmin / tmax</strong> spinboxes — adjust without restarting</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Per-condition colour legend</strong> from event_id mapping</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text">Time window options: 2, 5, 10, 20 seconds</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Left-click</strong> an epoch's shaded band → mark it bad (red); click again to unmark</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text">Dashed boundary lines · Pause / Resume · Clear · Screenshot</span>
               </div>
             </div>
             <div class="viz-media-wrap">
               <video autoplay muted loop playsinline>
                 <source src="https://mne-rt-org.github.io/mne-rt/_media/EpochPlot-1.4.mp4" type="video/mp4">
               </video>
             </div>
           </div>
         </div>

      .. code-block:: python

         ep = EpochPlot(
             ch_names=info["ch_names"],
             sfreq=1000,
             event_id={"target": 1, "standard": 2},
             tmin=-0.1,
             tmax=0.5,
         )
         ep.show()
         ep.push(chunk)       # continuous data — shape (n_ch, n_samples)
         ep.push_trigger(1)   # mark event code 1 at the current position
         ...
         ep.bad_epoch_ids     # -> [2, 5]  (ids the user marked bad by clicking)

      See :class:`mne_rt.viz.EpochPlot` for the full API reference.

   .. tab:: NFPlot

      .. raw:: html

         <div class="viz-tab-card">
           <div class="viz-tab-header">
             <div class="viz-tab-title-row">
               <h3 class="viz-tab-title">NFPlot</h3>
             </div>
             <p class="viz-tab-subtitle">Scrolling real-time neurofeedback signal monitor</p>
           </div>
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
      modality's protocol — see :doc:`protocols`.
      See :class:`mne_rt.viz.NFPlot` for the full API reference.

   .. tab:: ButterflyPlot

      .. raw:: html

         <div class="viz-tab-card">
           <div class="viz-tab-header">
             <div class="viz-tab-title-row">
               <h3 class="viz-tab-title">ButterflyPlot</h3>
             </div>
             <p class="viz-tab-subtitle">All channels overlaid per condition with region colour gradient</p>
           </div>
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

   .. tab:: CompareEvoked

      .. raw:: html

         <div class="viz-tab-card">
           <div class="viz-tab-header">
             <div class="viz-tab-title-row">
               <h3 class="viz-tab-title">CompareEvoked</h3>
             </div>
             <p class="viz-tab-subtitle">Per-channel large plots with all conditions overlaid and peak markers</p>
           </div>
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

   .. tab:: TopoPlot

      .. raw:: html

         <div class="viz-tab-card">
           <div class="viz-tab-header">
             <div class="viz-tab-title-row">
               <h3 class="viz-tab-title">TopoPlot</h3>
             </div>
             <p class="viz-tab-subtitle">Scalp-layout evoked display — one mini plot per electrode</p>
           </div>
           <div class="viz-tab-body">
             <p class="viz-tab-desc">
               One mini plot per electrode placed at its true 2-D scalp position
               (from <code>mne.channels.find_layout</code>).  Condition averages
               with ±1 SEM shading re-render after every accepted trial, giving an
               instant whole-brain view of the evolving ERP.
               Re-referencing, smoothing, and y-scale are all adjustable from the sidebar.
             </p>
             <div class="viz-feature-grid">
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Scalp-layout grid</strong> — true electrode positions (EEG &amp; MEG)</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>±1 SEM shading</strong> per condition, updates every trial</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Re-reference</strong> — None / Average / Mastoids</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Unit-aware</strong> — µV, fT, fT/cm auto-detected</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text">Stimulus-time marker · channel labels · export PNG</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text">Y-scale, line width, smoothing, background colour controls</span>
               </div>
             </div>
             <div class="viz-media-wrap">
               <video autoplay muted loop playsinline>
                 <source src="https://mne-rt-org.github.io/mne-rt/_media/TopoPlot-1.4.mp4" type="video/mp4">
               </video>
             </div>
           </div>
         </div>

      .. code-block:: python

         topo = TopoPlot(
             ch_names=ch_names,
             sfreq=1000,
             tmin=-0.1,
             tmax=0.5,
             event_id={"left": 1, "right": 2},
             montage="easycap-M1",
         )
         topo.update(epochs, conditions)   # call after each accepted trial

      See :class:`mne_rt.viz.TopoPlot` for the full API reference.

   .. tab:: TopomapPlot

      .. raw:: html

         <div class="viz-tab-card">
           <div class="viz-tab-header">
             <div class="viz-tab-title-row">
               <h3 class="viz-tab-title">TopomapPlot</h3>
             </div>
             <p class="viz-tab-subtitle">Live per-band power scalp topographic map</p>
           </div>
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

   .. tab:: PSDPlot

      .. raw:: html

         <div class="viz-tab-card">
           <div class="viz-tab-header">
             <div class="viz-tab-title-row">
               <h3 class="viz-tab-title">PSDPlot</h3>
             </div>
             <p class="viz-tab-subtitle">Live power spectrum over the baseline's</p>
           </div>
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

   .. tab:: SpectrogramPlot

      .. raw:: html

         <div class="viz-tab-card">
           <div class="viz-tab-header">
             <div class="viz-tab-title-row">
               <h3 class="viz-tab-title">SpectrogramPlot</h3>
             </div>
             <p class="viz-tab-subtitle">Power over time and frequency, scrolling</p>
           </div>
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

   .. tab:: OperatorPanel

      .. raw:: html

         <div class="viz-tab-card">
           <div class="viz-tab-header">
             <div class="viz-tab-title-row">
               <h3 class="viz-tab-title">OperatorPanel</h3>
             </div>
             <p class="viz-tab-subtitle">The experimenter's window during a session</p>
           </div>
           <div class="viz-tab-body">
             <p class="viz-tab-desc">
               Beside the viewers, for the person running the session: what it is doing,
               whether the signal is good, and the controls to act on it.
             </p>
             <div class="viz-feature-grid">
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Clock and state</strong>, windows, markers, condition, time paused</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Feedback</strong>: each value, its threshold and recent reward rate</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Signal quality</strong> per channel, and the channels bad in most recent windows</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Pause, mark, note, end</strong>, saved with the session; one-click marks on keys 1 to 9</span>
               </div>
             </div>
             <div class="viz-media-wrap">
               <video autoplay muted loop playsinline>
                 <source src="https://mne-rt-org.github.io/mne-rt/_media/OperatorPanel-1.4.mp4" type="video/mp4">
               </video>
             </div>
           </div>
         </div>

      .. code-block:: python

         nf.record_main(
             duration=300,
             modality="sensor_power",
             viewers=["nf", "operator"],
             viewer_options={"operator": {"marks": ["blink", "movement", "talking"]}},
         )
         nf.operator_events   # [(time, "pause" | "resume" | "mark" | "note" | "end", text), ...]

      Pausing withholds the feedback: windows are still recorded, with a
      ``paused`` column, but nothing is sent or rewarded, and NFPlot shows
      "Feedback paused". Closing the panel resumes the feedback. Ending the
      session saves it as usual and, under :meth:`~mne_rt.RTStream.run_blocks`,
      ends the remaining blocks too. Shortcuts: ``P`` pauses or resumes, ``M``
      marks an event with the typed label, ``1`` to ``9`` with the presets.

      See :class:`mne_rt.viz.OperatorPanel` for the full API reference.

   .. tab:: SessionReplay

      .. raw:: html

         <div class="viz-tab-card">
           <div class="viz-tab-header">
             <div class="viz-tab-title-row">
               <h3 class="viz-tab-title">SessionReplay</h3>
             </div>
             <p class="viz-tab-subtitle">Scrub through a saved session</p>
           </div>
           <div class="viz-tab-body">
             <p class="viz-tab-desc">
               After the session, for debriefing and teaching: the raw signal, the
               features, their rewards and the events, all at the same moment.
             </p>
             <div class="viz-feature-grid">
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Raw signal</strong> up to the cursor, channels chosen on the scalp, scaled with + and −</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Each feature</strong> with its threshold and rewarded windows</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Quality</strong>: SNR, artifact and rejected windows, channels found bad</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Click to jump</strong>, wheel to zoom, play at 0.5x to 8x, step by window</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Sent to the display</strong>: each value as a bar against its threshold, none where nothing was sent</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Debrief notes</strong> and marks, saved in the session's file</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Export a clip</strong> as MP4 or GIF, for talks and teaching</span>
               </div>
             </div>
             <div class="viz-media-wrap">
               <img src="_static/viz/SessionReplay.png" alt="SessionReplay: occipital raw signal above alpha power with its threshold, rewards and a debrief note; beside them the value sent to the display and the debrief notes">
             </div>
           </div>
         </div>

      .. code-block:: python

         nf.record_main(duration=300, modality="sensor_power", save=("raw",))

         from mne_rt.viz import SessionReplay

         replay = SessionReplay(nf.subject_dir / "beh" / "sub-01_ses-01_task-neurofeedback_beh.json")
         replay.show()

      Or from a terminal: ``mne-rt replay <path to the _beh.json>``. The raw
      signal is shown when the session saved it (``save=("raw",)``), and the
      quality rows when it tracked them (``track=``). The status bar reads out
      the window under the cursor; *Analyse window* opens its spectrum, against
      the baseline's, and its topomap, following the cursor. Beside the
      features, the values sent to the participant's display (on OSC or LSL) for
      that window, and the debrief notes: each added at the cursor and saved in
      the session's file under ``"debrief"``, apart from the operator's. Space
      plays or pauses, the arrow keys step one window, ``+`` and ``-`` scale the
      raw signal; a double click shows the whole session again.

      *Export clip* writes the part of the session in view as an MP4 or a GIF,
      at the chosen speed; :meth:`~mne_rt.viz.SessionReplay.export` and
      ``mne-rt replay <file> --export clip.mp4`` choose the span.

      **Several runs** compare in :class:`~mne_rt.viz.RunComparison`: each run
      a row on one time axis and one scale, with its threshold, rewards and
      conditions, and beside it the run's block average: the feature over each
      condition's blocks, aligned to the block's start, with its SD. Beside
      them each run's reward rate in each condition, and *Over runs* the
      regulation effect (task minus rest, as Cohen's d) with its slope;
      transfer runs are hollow and left out of the slope. *Change from
      baseline* shows each run in its own baseline's SDs, so runs on different
      days compare. A double click opens a run in the replay at the cursor.

      .. image:: _static/viz/RunComparison.png
         :alt: RunComparison: four runs as change from baseline, each with its rest and task block averages, and the regulation effect rising over runs with the transfer run hollow

      .. code-block:: python

         from mne_rt.viz import RunComparison

         runs = sorted((nf.subject_dir / "beh").glob("*_run-*_beh.json"))
         win = RunComparison(runs, transfer=["run 4"], reference="baseline")
         win.show()
         win.effects()  # each run's task and rest means and Cohen's d

      Or ``mne-rt replay <run 1> <run 2> ...``.

      See :class:`mne_rt.viz.SessionReplay` for the full API reference.

   .. tab:: TFRPlot

      .. raw:: html

         <div class="viz-tab-card">
           <div class="viz-tab-header">
             <div class="viz-tab-title-row">
               <h3 class="viz-tab-title">TFRPlot</h3>
             </div>
             <p class="viz-tab-subtitle">Morlet wavelet time-frequency heatmaps across conditions</p>
           </div>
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

   .. tab:: BrainPlot

      .. raw:: html

         <div class="viz-tab-card">
           <div class="viz-tab-header">
             <div class="viz-tab-title-row">
               <h3 class="viz-tab-title">BrainPlot</h3>
             </div>
             <p class="viz-tab-subtitle">Interactive 3-D cortical surface with colour-mapped source activity</p>
           </div>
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

   .. tab:: EvokedBrainPlot

      .. raw:: html

         <div class="viz-tab-card">
           <div class="viz-tab-header">
             <div class="viz-tab-title-row">
               <h3 class="viz-tab-title">EvokedBrainPlot</h3>
             </div>
             <p class="viz-tab-subtitle">Each condition's evoked response on the cortex, as epochs arrive</p>
           </div>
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

   .. tab:: ConnectivityPlot

      .. raw:: html

         <div class="viz-tab-card">
           <div class="viz-tab-header">
             <div class="viz-tab-title-row">
               <h3 class="viz-tab-title">ConnectivityPlot</h3>
             </div>
             <p class="viz-tab-subtitle">The pairs each connectivity modality computes, live</p>
           </div>
           <div class="viz-tab-body">
             <p class="viz-tab-desc">
               An experimenter's view of connectivity neurofeedback: the pairs each
               connectivity modality computes, which otherwise reach the screen only
               as their mean in the NF trace.  Sensor pairs are drawn as edges on
               MNE's head, source pairs on MNE-Connectivity's circle of every ROI of
               the atlas; each edge's colour and width follow its value.  Beside them,
               each pair's value over time and the modality's own, so it shows which
               connection drives the feedback.  It costs the real-time loop nothing:
               the per-pair values are computed already.
             </p>
             <div class="viz-feature-grid">
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Sensor pairs on MNE's head</strong> — as <code>mne.viz.plot_sensors</code> draws it, bad channels outlined</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Source pairs on the atlas circle</strong> — every ROI, homologous ones facing each other</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Edges follow their values</strong> — colour and width, on a colour bar of the values on show</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Each pair over time</strong> — with the modality's value, 10 s to 120 s</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Pick the pairs shown</strong> — in the side panel or the legend</span>
               </div>
               <div class="viz-feature-item">
                 <span class="viz-fi-icon">✓</span>
                 <span class="viz-fi-text"><strong>Every connectivity modality</strong> — one selector, pause while the data keeps coming</span>
               </div>
             </div>
             <div class="viz-media-wrap">
               <video autoplay muted loop playsinline>
                 <source src="https://mne-rt-org.github.io/mne-rt/_media/ConnectivityPlot-1.4.mp4" type="video/mp4">
               </video>
             </div>
           </div>
         </div>

      .. code-block:: python

         # Opened by record_main, fed every analysis window:
         nf.record_main(
             duration=300,
             modality=["sensor_connectivity", "source_connectivity"],
             viewers=["nf", "connectivity"],
         )

      From the command line: ``mne-rt run ... --connectivity``. See
      :class:`mne_rt.viz.ConnectivityPlot` for the full API reference.
