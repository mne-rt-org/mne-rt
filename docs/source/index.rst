.. raw:: html

    <div style="text-align:center; margin-bottom:20px;">
        <img class="only-light" src="_static/mne_rt_logo.png" alt="MNE-RT Logo" width="500" style="max-width:100%; height:auto;"/>
        <img class="only-dark" src="_static/mne_rt_logo_dark.png" alt="MNE-RT Logo" width="500" style="max-width:100%; height:auto;"/>
    </div>

.. raw:: html

    <p class="home-tagline"><strong>MNE-RT</strong> is an open-source Python library for
    real-time M/EEG signal processing and analysis, built on
    <a href="https://mne.tools">MNE-Python</a>,
    <a href="https://mne.tools/mne-lsl">MNE-LSL</a> and
    <a href="https://mne.tools/mne-connectivity">MNE-Connectivity</a>.
    It covers the whole real-time pipeline, from the amplifier to a 3-D brain display,
    in one API made for neurofeedback, BCI, and clinical or basic-science monitoring.</p>
    <p class="home-links">
      <a href="install.html">Install</a>
      <a href="tutorial.html">Tutorial</a>
      <a href="auto_examples/index.html">Examples</a>
      <a href="api.html">API</a>
    </p>

    <div class="home-grid">
      <a class="home-card" href="modalities.html">
        <span class="home-card-title">Features</span>
        <span class="home-card-text">22 neurofeedback modalities in sensor or source space: band power, ERD/ERS, microstates, phase, coupling and connectivity.</span>
      </a>
      <a class="home-card" href="denoising.html">
        <span class="home-card-title">Artifact correction</span>
        <span class="home-card-text">ASR, online ICA, adaptive LMS, GEDAI and Maxwell filtering as data arrive, with bad channels and bad windows flagged.</span>
      </a>
      <a class="home-card" href="protocols.html">
        <span class="home-card-title">Protocols</span>
        <span class="home-card-text">When to reward: thresholds, z-scores, percentiles, staircases, operant schedules, reinforcement learning and sham.</span>
      </a>
      <a class="home-card" href="visualization.html">
        <span class="home-card-title">Live viewers</span>
        <span class="home-card-text">Eleven windows, from raw traces and evoked responses to time-frequency maps, connectivity and the 3-D brain.</span>
      </a>
      <a class="home-card" href="decoding.html">
        <span class="home-card-title">Decoding</span>
        <span class="home-card-text">A classifier trained on calibration epochs with MNE and scikit-learn, queried every window.</span>
      </a>
      <a class="home-card" href="cli.html">
        <span class="home-card-title">Command line</span>
        <span class="home-card-text">A whole session from one YAML file, with feedback sent over OSC or LSL to PsychoPy, Max/MSP and more.</span>
      </a>
    </div>

.. toctree::
   :hidden:
   :caption: Getting started

   install
   tutorial

.. toctree::
   :hidden:
   :caption: Reference

   api
   visualization
   cli
   denoising
   modalities
   decoding
   protocols
   whats_new

.. toctree::
   :hidden:
   :caption: Examples

   auto_examples/index

Install
-------

.. code-block:: bash

    pip install "mne-rt[pyqt6]"

conda, uv and the optional extras are in :doc:`install`.

Quick start
-----------

.. code-block:: python

    from mne_rt import RTStream

    nf = RTStream(
        "sub01",
        session="01",
        subjects_dir="/data/subjects",
        montage="easycap-M1",
    )
    nf.connect_to_lsl(mock_lsl=True)  # or a real amplifier
    nf.record_main(
        duration=300,
        modality=["sensor_power", "erd_ers"],
        show_nf_signal=True,
    )

Cite
----

If you use MNE-RT, please cite:

.. tabs::

    .. tab:: APA

        .. code-block:: none

            Shabestari, P. S., Ribes, D., Défayes, L., Cai, D., Groves, E.,
            Behjat, H. H., … & Neff, P. (2025). Advances on Real Time M/EEG
            Neural Feature Extraction. IEEE CBMS 2025.

    .. tab:: BibTeX

        .. code-block:: bibtex

            @inproceedings{shabestari2025advances,
                title   = {Advances on Real Time M/EEG Neural Feature Extraction},
                author  = {Shabestari, Payam S and others},
                booktitle = {2025 IEEE 38th CBMS},
                pages   = {337--338},
                year    = {2025},
                organization = {IEEE}
            }

.. raw:: html

    <hr>
    <p class="home-credit">MNE-RT is supported by the
    <a href="https://www.snf.ch/en">Swiss National Science Foundation</a> (grant 208164,
    <em>Advancing Neurofeedback in Tinnitus</em>) and the
    <a href="https://www.fcbg.ch">Fondation Campus Biotech Geneva</a>.</p>
    <p class="home-logos">
      <a href="https://www.snf.ch/en"><img class="only-light snf" src="_static/SNF.png" alt="Swiss National Science Foundation"><img class="only-dark snf" src="_static/SNF_dark.png" alt="Swiss National Science Foundation"></a>
      <img class="only-light" src="_static/fcbg-logo.png" alt="Fondation Campus Biotech Geneva" height="96">
      <img class="only-dark" src="_static/fcbg-logo-dark.png" alt="Fondation Campus Biotech Geneva" height="96">
      <img class="dark-light" src="_static/neuro-logo.png" alt="Neuro" height="96">
    </p>
    <p class="home-credit"><sub>Developed by <strong>Payam S. Shabestari</strong></sub></p>
