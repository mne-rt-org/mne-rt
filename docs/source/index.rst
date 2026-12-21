:html_theme.sidebar_secondary.remove: true

.. raw:: html

    <div class="home-logo">
      <img class="only-light" src="_static/mne_rt_logo.png" alt="MNE-RT"/>
      <img class="only-dark" src="_static/mne_rt_logo_dark.png" alt="MNE-RT"/>
    </div>

    <p class="home-tagline"><strong>MNE-RT</strong> is an open-source Python library for
    real-time M/EEG signal processing and analysis, built on
    <a href="https://mne.tools">MNE-Python</a>,
    <a href="https://mne.tools/mne-lsl">MNE-LSL</a> and
    <a href="https://mne.tools/mne-connectivity">MNE-Connectivity</a>.
    It covers the whole real-time pipeline, from the amplifier to a 3-D brain display,
    in one API made for neurofeedback, BCI, and clinical or basic-science monitoring.</p>
    <p class="home-links">
      <a class="home-primary" href="get_started.html">Get started</a>
      <a href="install.html">Install</a>
      <a href="auto_tutorials/index.html">Tutorials</a>
      <a href="auto_examples/index.html">Examples</a>
      <a href="api.html">API</a>
    </p>

    <div class="home-grid">
      <a class="home-card" href="modalities.html">
        <video class="home-card-media" src="_static/home/features.mp4" autoplay muted loop playsinline aria-hidden="true"></video>
        <span class="home-card-body">
          <span class="home-card-title">Features</span>
          <span class="home-card-text">22 neurofeedback modalities in sensor or source space: band power, ERD/ERS, microstates, phase, coupling and connectivity.</span>
        </span>
        <span class="home-card-hint"><strong>Features</strong>Choose what to feed back, computed every half second.</span>
      </a>
      <a class="home-card" href="denoising.html">
        <video class="home-card-media" src="_static/home/artifacts.mp4" autoplay muted loop playsinline aria-hidden="true"></video>
        <span class="home-card-body">
          <span class="home-card-title">Artifact correction</span>
          <span class="home-card-text">ASR, online ICA, adaptive LMS, GEDAI and Maxwell filtering as data arrive, with bad channels and bad windows flagged.</span>
        </span>
        <span class="home-card-hint"><strong>Artifact correction</strong>Clean the signal before it becomes feedback.</span>
      </a>
      <a class="home-card" href="protocols.html">
        <video class="home-card-media" src="_static/home/protocols.mp4" autoplay muted loop playsinline aria-hidden="true"></video>
        <span class="home-card-body">
          <span class="home-card-title">Protocols</span>
          <span class="home-card-text">When to reward: thresholds, z-scores, percentiles, staircases, operant schedules, reinforcement learning and sham.</span>
        </span>
        <span class="home-card-hint"><strong>Protocols</strong>Decide when a window earns its reward.</span>
      </a>
      <a class="home-card" href="visualization.html">
        <video class="home-card-media" src="_static/home/viewers.mp4" autoplay muted loop playsinline aria-hidden="true"></video>
        <span class="home-card-body">
          <span class="home-card-title">Live viewers</span>
          <span class="home-card-text">Sixteen windows, from raw traces and evoked responses to the 3-D brain, the operator panel and session replay.</span>
        </span>
        <span class="home-card-hint"><strong>Live viewers</strong>Watch the signal, the feedback and the brain as they happen.</span>
      </a>
      <a class="home-card" href="decoding.html">
        <video class="home-card-media" src="_static/home/decoding.mp4" autoplay muted loop playsinline aria-hidden="true"></video>
        <span class="home-card-body">
          <span class="home-card-title">Decoding</span>
          <span class="home-card-text">A classifier trained on calibration epochs with MNE and scikit-learn, queried every window.</span>
        </span>
        <span class="home-card-hint"><strong>Decoding</strong>Turn calibration trials into a live classifier.</span>
      </a>
      <a class="home-card" href="cli.html">
        <video class="home-card-media" src="_static/home/cli.mp4" autoplay muted loop playsinline aria-hidden="true"></video>
        <span class="home-card-body">
          <span class="home-card-title">Command line</span>
          <span class="home-card-text">A whole session from one command, with feedback sent over OSC or LSL to PsychoPy, Max/MSP and more.</span>
        </span>
        <span class="home-card-hint"><strong>Command line</strong>Run a whole session with one command.</span>
      </a>
    </div>

.. toctree::
   :hidden:
   :caption: Getting started

   get_started
   install
   auto_tutorials/index
   auto_examples/index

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
   latency
   whats_new

.. rst-class:: home-section

Install
-------

.. code-block:: bash

    pip install "mne-rt[pyqt6]"

conda, uv and the optional extras are in :doc:`install`; :doc:`get_started` goes
from there to a first session.

.. rst-class:: home-section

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
        viewers=["nf", "raw"],
    )

.. raw:: html

    <hr class="home-rule">
    <p class="home-credit">MNE-RT is supported by the
    <a href="https://www.snf.ch/en">Swiss National Science Foundation</a> (grant 208164,
    <em>Advancing Neurofeedback in Tinnitus</em>) and the
    <a href="https://www.fcbg.ch">Fondation Campus Biotech Geneva</a>.</p>
    <p class="home-logos">
      <a href="https://www.snf.ch/en"><img class="only-light snf" src="_static/SNF.png" alt="Swiss National Science Foundation"><img class="only-dark snf" src="_static/SNF_dark.png" alt="Swiss National Science Foundation"></a>
      <img class="only-light" src="_static/fcbg-logo.png" alt="Fondation Campus Biotech Geneva">
      <img class="only-dark" src="_static/fcbg-logo-dark.png" alt="Fondation Campus Biotech Geneva">
      <img class="dark-light" src="_static/neuro-logo.png" alt="Neuro">
    </p>
