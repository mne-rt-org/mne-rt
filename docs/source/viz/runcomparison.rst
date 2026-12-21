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
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Overlay</strong> every run on one plot, later runs brighter, with each run's block average of the task</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Align</strong> each run on its first block of a condition, so the blocks line up</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>A whole subject</strong> every session's runs, in order, from the subject's folder</span>
         </div>
         <div class="viz-feature-item">
           <span class="viz-fi-icon">✓</span>
           <span class="viz-fi-text"><strong>Export</strong> the figure (PNG) and its table (CSV) for a report or a spreadsheet</span>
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

   # Every run of a subject, overlaid, each from its first "up" block
   win = RunComparison.from_subject(nf.subject_dir.parent, layout="overlay", align="up")
   win.save_figure("runs.png")
   win.save_table("runs.csv")  # each run's reward rates, means and Cohen's d

Or ``mne-rt replay <run 1> <run 2> ...`` (or ``mne-rt replay <subject folder>``),
with ``--task``, ``--rest``, ``--transfer``, ``--reference``, ``--layout`` and
``--align``.

See :class:`mne_rt.viz.RunComparison` for the full API reference.
