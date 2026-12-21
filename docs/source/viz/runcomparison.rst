.. _viz-runcomparison:

RunComparison
=============

Several runs side by side, with their block averages, reward rates and the effect over runs. Compare runs within and across sessions.

.. raw:: html

   <div class="viz-tab-card">
     <div class="viz-tab-body">
       <p class="viz-tab-desc">
         After several runs, to see whether the participant is learning: the
         same feature in each run, with its threshold and rewards, side by
         side, how often each run was rewarded in each condition, and how far
         task and rest drew apart, run by run.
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
           <span class="viz-fi-text"><strong>Block average</strong> beside each run: the feature over each condition's blocks, from the block's start, with its SD</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Reward rate</strong> of each run, over all its windows and in each condition</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Over runs</strong> the regulation effect (task minus rest, as Cohen's d), the reward rate or the task's mean, with its slope</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Transfer runs</strong> drawn hollow and left out of the slope</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Change from baseline</strong> each run in its own baseline's SDs, so runs on different days compare</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>One cursor</strong> through every run; click to jump, wheel to zoom</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Double click</strong> a run to open it in SessionReplay at the cursor</span>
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
   win = RunComparison(runs, transfer=["run 4"], reference="baseline")
   win.show()
   win.effects()  # each run's task and rest means and Cohen's d

Or ``mne-rt replay <run 1> <run 2> ...``, with ``--task``, ``--rest``,
``--transfer`` and ``--reference``.

See :class:`mne_rt.viz.RunComparison` for the full API reference.
