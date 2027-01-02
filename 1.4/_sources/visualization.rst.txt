.. _visualization:

Visualisation
=============

Each viewer is a window of its own. In a neurofeedback session,
:meth:`~mne_rt.RTStream.record_main` opens the ones named in ``viewers=``
(the signal, feedback, source and operator windows) and feeds them; the
epochs and evoked viewers are made and fed by hand, and
:class:`~mne_rt.viz.SessionReplay` and :class:`~mne_rt.viz.RunComparison`
read saved sessions; :class:`~mne_rt.viz.SessionMonitor` shows the session in a
web browser. The live ones refresh from a timer and read from a queue, so
none of them can hold up acquisition. Pick one by what you need to see.

Live signal
-----------

What the amplifier sends, before it becomes feedback.

.. raw:: html

   <div class="viz-gallery">
     <a class="viz-card" href="viz/rawplot.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/RawPlot-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">RawPlot</span>
         <span class="viz-card-what">The raw traces, scrolling.</span>
         <span class="viz-card-when">Check the signal before and during a session: bad channels, artifacts, filters.</span>
       </span>
     </a>
     <a class="viz-card" href="viz/psdplot.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/PSDPlot-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">PSDPlot</span>
         <span class="viz-card-what">The power spectrum of each channel, on a scalp map, against the baseline's.</span>
         <span class="viz-card-when">Check that the band you train is there.</span>
       </span>
     </a>
     <a class="viz-card" href="viz/spectrogramplot.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/SpectrogramPlot-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">SpectrogramPlot</span>
         <span class="viz-card-what">Power over time and frequency, scrolling.</span>
         <span class="viz-card-when">Watch a rhythm come and go.</span>
       </span>
     </a>
   </div>

Feedback
--------

What the participant is trained on, and where on the scalp.

.. raw:: html

   <div class="viz-gallery">
     <a class="viz-card" href="viz/nfplot.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/NFPlot-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">NFPlot</span>
         <span class="viz-card-what">The features the participant is trained on, with their thresholds and rewards.</span>
         <span class="viz-card-when">The main window of a neurofeedback session.</span>
       </span>
     </a>
     <a class="viz-card" href="viz/topomapplot.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/TopomapPlot-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">TopomapPlot</span>
         <span class="viz-card-what">Band power over the scalp, live.</span>
         <span class="viz-card-when">See where a rhythm is and whether it moves.</span>
       </span>
     </a>
   </div>

Source and connectivity
-----------------------

The same, on the cortex and between regions.

.. raw:: html

   <div class="viz-gallery">
     <a class="viz-card" href="viz/brainplot.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/BrainPlot-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">BrainPlot</span>
         <span class="viz-card-what">Source activity on the cortex, live.</span>
         <span class="viz-card-when">For feedback in source space.</span>
       </span>
     </a>
     <a class="viz-card" href="viz/connectivityplot.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/ConnectivityPlot-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">ConnectivityPlot</span>
         <span class="viz-card-what">The pairs a connectivity feature computes, live.</span>
         <span class="viz-card-when">For connectivity feedback.</span>
       </span>
     </a>
     <a class="viz-card" href="viz/evokedbrainplot.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/EvokedBrainPlot-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">EvokedBrainPlot</span>
         <span class="viz-card-what">Each condition's evoked response on the cortex, as epochs arrive.</span>
         <span class="viz-card-when">For ERP studies in source space.</span>
       </span>
     </a>
   </div>

Epochs and evoked
-----------------

Responses to events, building up as trials arrive.

.. raw:: html

   <div class="viz-gallery">
     <a class="viz-card" href="viz/epochplot.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/EpochPlot-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">EpochPlot</span>
         <span class="viz-card-what">The signal with its triggers and epochs.</span>
         <span class="viz-card-when">Check that events arrive and epochs are cut where they should be.</span>
       </span>
     </a>
     <a class="viz-card" href="viz/butterflyplot.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/ButterflyPlot-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">ButterflyPlot</span>
         <span class="viz-card-what">Every channel's evoked response, per condition.</span>
         <span class="viz-card-when">See an ERP build up as trials arrive.</span>
       </span>
     </a>
     <a class="viz-card" href="viz/compareevoked.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/CompareEvoked-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">CompareEvoked</span>
         <span class="viz-card-what">Conditions overlaid on chosen channels, with their peaks.</span>
         <span class="viz-card-when">Compare conditions during the session.</span>
       </span>
     </a>
     <a class="viz-card" href="viz/topoplot.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/TopoPlot-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">TopoPlot</span>
         <span class="viz-card-what">The evoked response at each electrode, on the scalp layout.</span>
         <span class="viz-card-when">See where it appears.</span>
       </span>
     </a>
     <a class="viz-card" href="viz/tfrplot.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/TFRPlot-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">TFRPlot</span>
         <span class="viz-card-what">Time-frequency power per condition.</span>
         <span class="viz-card-when">Event-related changes in a rhythm, such as ERD and ERS.</span>
       </span>
     </a>
   </div>

Operator and replay
-------------------

For the experimenter during a session, and for everyone after it.

.. raw:: html

   <div class="viz-gallery">
     <a class="viz-card" href="viz/operatorpanel.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/OperatorPanel-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">OperatorPanel</span>
         <span class="viz-card-what">The experimenter's window: session state, signal quality, pause, marks and notes.</span>
         <span class="viz-card-when">Keep it open during every session.</span>
       </span>
     </a>
     <a class="viz-card" href="viz/sessionmonitor.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/SessionMonitor-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">SessionMonitor</span>
         <span class="viz-card-what">The session in a web browser, read-only: progress, each feature with its threshold, channels and notes.</span>
         <span class="viz-card-when">For an operator outside the shielded room, on any computer or tablet.</span>
       </span>
     </a>
     <a class="viz-card" href="viz/sessionreplay.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/SessionReplay-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">SessionReplay</span>
         <span class="viz-card-what">Scrub through a saved session: raw signal, features, rewards and markers.</span>
         <span class="viz-card-when">For debriefing and teaching.</span>
       </span>
     </a>
     <a class="viz-card" href="viz/runcomparison.html">
       <span class="viz-card-frame"><video class="viz-card-media" src="https://mne-rt-org.github.io/mne-rt/_media/RunComparison-1.4.mp4#t=0.5" muted loop playsinline preload="metadata" aria-hidden="true"></video></span>
       <span class="viz-card-body">
         <span class="viz-card-title">RunComparison</span>
         <span class="viz-card-what">Several runs side by side, with their block averages, reward rates and the effect over runs.</span>
         <span class="viz-card-when">Compare runs within and across sessions.</span>
       </span>
     </a>
   </div>

.. raw:: html

   <script>
   // A card's clip plays only while it is on screen, and not at all for
   // readers who asked for less motion.
   (function () {
     if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
     var seen = new IntersectionObserver(function (entries) {
       entries.forEach(function (e) {
         if (e.isIntersecting) { e.target.play().catch(function () {}); } else { e.target.pause(); }
       });
     }, { threshold: 0.4 });
     document.querySelectorAll("video.viz-card-media").forEach(function (v) { seen.observe(v); });
   })();
   </script>

.. toctree::
   :hidden:

   viz/rawplot
   viz/psdplot
   viz/spectrogramplot
   viz/nfplot
   viz/topomapplot
   viz/brainplot
   viz/connectivityplot
   viz/evokedbrainplot
   viz/epochplot
   viz/butterflyplot
   viz/compareevoked
   viz/topoplot
   viz/tfrplot
   viz/operatorpanel
   viz/sessionmonitor
   viz/sessionreplay
   viz/runcomparison
