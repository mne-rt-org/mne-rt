.. _viz-runcomparison:

RunComparison
=============

Several runs of a session side by side, with their reward rates. Compare runs within and across sessions.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         After several runs, to see whether the participant is learning: the
         same feature in each run, with its threshold and rewards, side by
         side, and how often each run was rewarded in each condition.
       </p>
       <div class="viz-feature-grid">
       <div class="viz-feature-item">
         <span class="viz-fi-icon">✓</span>
         <span class="viz-fi-text"><strong>Each run a row</strong> on one time axis (seconds from its start) and one scale for the feature</span>
       </div>
       <div class="viz-feature-item">
         <span class="viz-fi-icon">✓</span>
         <span class="viz-fi-text"><strong>Threshold and rewards</strong> each window's threshold, its rewarded windows and its pauses</span>
       </div>
       <div class="viz-feature-item">
         <span class="viz-fi-icon">✓</span>
         <span class="viz-fi-text"><strong>Conditions</strong> as a strip above each run, from the session's markers</span>
       </div>
       <div class="viz-feature-item">
         <span class="viz-fi-icon">✓</span>
         <span class="viz-fi-text"><strong>Reward rate</strong> of each run, over all its windows and in each condition, as grouped bars</span>
       </div>
       <div class="viz-feature-item">
         <span class="viz-fi-icon">✓</span>
         <span class="viz-fi-text"><strong>One cursor</strong> through every run, with each run's value at that time in the status bar</span>
       </div>
       <div class="viz-feature-item">
         <span class="viz-fi-icon">✓</span>
         <span class="viz-fi-text"><strong>Click to jump</strong>, wheel to zoom, <em>Whole runs</em> to zoom out</span>
       </div>
       <div class="viz-feature-item">
         <span class="viz-fi-icon">✓</span>
         <span class="viz-fi-text"><strong>Double click</strong> a run to open it in SessionReplay at the cursor</span>
       </div>
       <div class="viz-feature-item">
         <span class="viz-fi-icon">✓</span>
         <span class="viz-fi-text"><strong>Any feature</strong> the runs share, chosen in the list</span>
       </div>
       </div>
       <div class="viz-media-wrap">
         <video autoplay muted loop playsinline>
           <source src="https://mne-rt-org.github.io/mne-rt/_media/RunComparison-1.4.mp4" type="video/mp4">
         </video>
       </div>
     </div>
   </div>

.. code-block:: python

   from mne_rt.viz import RunComparison

   runs = sorted((nf.subject_dir / "beh").glob("*_run-*_beh.json"))
   RunComparison(runs).show()

Or ``mne-rt replay <run 1> <run 2> ...``.

See :class:`mne_rt.viz.RunComparison` for the full API reference.
