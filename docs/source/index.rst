:html_theme.sidebar_secondary.remove: true

.. title:: Real-time M/EEG in Python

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
    </p>

    <div class="home-grid">
      <a class="home-card" href="auto_tutorials/features/index.html">
        <video class="home-card-media" src="_static/home/protocols.mp4" autoplay muted loop playsinline aria-hidden="true"></video>
        <span class="home-card-body">
          <span class="home-card-title">Neurofeedback</span>
          <span class="home-card-text">22 features in sensor or source space, rewarded by adaptive or sham protocols and sent over OSC or LSL.</span>
        </span>
        <span class="home-card-hint"><strong>Neurofeedback</strong>Choose what to feed back, and when it earns its reward.</span>
      </a>
      <a class="home-card" href="decoding.html">
        <video class="home-card-media" src="_static/home/decoding.mp4" autoplay muted loop playsinline aria-hidden="true"></video>
        <span class="home-card-body">
          <span class="home-card-title">BCI and decoding</span>
          <span class="home-card-text">A classifier trained on calibration epochs with MNE and scikit-learn, queried every window, and epochs averaged live as they arrive.</span>
        </span>
        <span class="home-card-hint"><strong>BCI and decoding</strong>Turn calibration trials into a live classifier.</span>
      </a>
      <a class="home-card" href="denoising.html">
        <video class="home-card-media" src="_static/home/artifacts.mp4" autoplay muted loop playsinline aria-hidden="true"></video>
        <span class="home-card-body">
          <span class="home-card-title">Artifact correction</span>
          <span class="home-card-text">ASR, online ICA, adaptive LMS, GEDAI and Maxwell filtering as data arrive, with bad channels and bad windows flagged.</span>
        </span>
        <span class="home-card-hint"><strong>Artifact correction</strong>Clean the signal before it becomes feedback.</span>
      </a>
      <a class="home-card" href="viz/operatorpanel.html">
        <video class="home-card-media" src="_static/home/monitoring.mp4" autoplay muted loop playsinline aria-hidden="true"></video>
        <span class="home-card-body">
          <span class="home-card-title">Monitoring and quality</span>
          <span class="home-card-text">Each channel's quality, the session's state, pauses, marks and notes; and read-only, in a browser elsewhere.</span>
        </span>
        <span class="home-card-hint"><strong>Monitoring and quality</strong>Keep an eye on the session, from the room or from afar.</span>
      </a>
      <a class="home-card" href="auto_examples/index.html#study-design">
        <video class="home-card-media" src="_static/home/studies.mp4" autoplay muted loop playsinline aria-hidden="true"></video>
        <span class="home-card-body">
          <span class="home-card-title">Studies and replay</span>
          <span class="home-card-text">Blocks, sham and transfer runs, saved in BIDS; any session replayed window by window, and a subject's runs compared.</span>
        </span>
        <span class="home-card-hint"><strong>Studies and replay</strong>Design the study, then see what happened in it.</span>
      </a>
      <a class="home-card" href="visualization.html">
        <video class="home-card-media" src="_static/home/viewers.mp4" autoplay muted loop playsinline aria-hidden="true"></video>
        <span class="home-card-body">
          <span class="home-card-title">Live viewers</span>
          <span class="home-card-text">Sixteen windows, from raw traces and evoked responses to the 3-D brain and the spectrum over time.</span>
        </span>
        <span class="home-card-hint"><strong>Live viewers</strong>Watch the signal, the feedback and the brain as they happen.</span>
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
   decoding
   protocols
   latency
   whats_new
   roadmap

.. raw:: html

    <section class="home-session" aria-labelledby="home-session-title">
    <h2 id="home-session-title" class="home-session-title">A session, end to end</h2>
    <svg class="home-flow" viewBox="0 0 960 478" role="group" aria-labelledby="home-flow-name" aria-describedby="home-flow-desc">
      <title id="home-flow-name">A session's closed loop</title>
      <desc id="home-flow-desc">The participant's EEG or MEG reaches MNE-RT over LSL. Once, before the loop, the baseline finds the bad channels and fits the artifact models, the source kernel and the protocol's reference. Then every window is cleaned, its features extracted and combined, and judged by the protocol; the feedback goes over OSC or LSL to PsychoPy, Unity or Max, and the task's markers come back over LSL. The live viewers and the operator panel show the session as it runs, and every window is saved in BIDS, to be replayed and compared after the session.</desc>
      <defs>
        <linearGradient id="home-flow-brand" x1="0" x2="1">
          <stop offset="0" stop-color="#7a58b0"/><stop offset="1" stop-color="#2fb3c4"/>
        </linearGradient>
        <marker id="home-flow-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path class="home-flow-head" d="M0,0 L10,5 L0,10 z"/>
        </marker>
      </defs>

      <rect class="home-flow-node" x="16" y="180" width="150" height="90" rx="12"/>
      <text class="home-flow-title" x="91" y="218" text-anchor="middle">Participant</text>
      <text class="home-flow-sub" x="91" y="240" text-anchor="middle">EEG or MEG amplifier</text>

      <line class="home-flow-link" x1="166" y1="225" x2="228" y2="225" marker-end="url(#home-flow-arrow)"/>
      <text class="home-flow-label" x="197" y="213" text-anchor="middle">LSL</text>

      <rect class="home-flow-core" x="232" y="20" width="458" height="350" rx="16"/>
      <text class="home-flow-brand" x="254" y="52">MNE-RT</text>
      <text class="home-flow-sub" x="668" y="52" text-anchor="end">from the amplifier to the feedback</text>

      <a href="auto_tutorials/intro/20_first_session.html">
        <rect class="home-flow-band" x="254" y="68" width="414" height="52" rx="10"/>
        <text class="home-flow-title small" x="461" y="90" text-anchor="middle">Before the loop: the baseline</text>
        <text class="home-flow-sub" x="461" y="109" text-anchor="middle">bad channels · artifact models · source kernel · reference</text>
      </a>
      <line class="home-flow-link" x1="461" y1="120" x2="461" y2="138" marker-end="url(#home-flow-arrow)"/>
      <text class="home-flow-caption" x="254" y="152">every window, as the samples arrive</text>

      <rect class="home-flow-chip c1" x="254" y="160" width="130" height="110" rx="10"/>
      <text class="home-flow-title" x="319" y="188" text-anchor="middle">Clean</text>
      <text class="home-flow-sub" x="319" y="212" text-anchor="middle">ASR · ORICA · LMS</text>
      <text class="home-flow-sub" x="319" y="230" text-anchor="middle">GEDAI · Maxwell</text>
      <text class="home-flow-sub" x="319" y="248" text-anchor="middle">flags bad windows</text>
      <line class="home-flow-link" x1="384" y1="215" x2="394" y2="215" marker-end="url(#home-flow-arrow)"/>
      <rect class="home-flow-chip c3" x="396" y="160" width="130" height="110" rx="10"/>
      <text class="home-flow-title" x="461" y="188" text-anchor="middle">Extract</text>
      <text class="home-flow-sub" x="461" y="212" text-anchor="middle">22 features</text>
      <text class="home-flow-sub" x="461" y="230" text-anchor="middle">sensor or source</text>
      <text class="home-flow-sub" x="461" y="248" text-anchor="middle">combined into one</text>
      <line class="home-flow-link" x1="526" y1="215" x2="536" y2="215" marker-end="url(#home-flow-arrow)"/>
      <rect class="home-flow-chip c5" x="538" y="160" width="130" height="110" rx="10"/>
      <text class="home-flow-title" x="603" y="188" text-anchor="middle">Judge</text>
      <text class="home-flow-sub" x="603" y="212" text-anchor="middle">threshold, z-score</text>
      <text class="home-flow-sub" x="603" y="230" text-anchor="middle">staircase, RL, sham</text>
      <text class="home-flow-sub" x="603" y="248" text-anchor="middle">rewarded or not</text>

      <a href="visualization.html">
        <rect class="home-flow-pill" x="254" y="292" width="130" height="56" rx="28"/>
        <text class="home-flow-title small" x="319" y="316" text-anchor="middle">Live viewers</text>
        <text class="home-flow-sub" x="319" y="334" text-anchor="middle">signal, brain</text>
      </a>
      <a href="viz/operatorpanel.html">
        <rect class="home-flow-pill" x="396" y="292" width="130" height="56" rx="28"/>
        <text class="home-flow-title small" x="461" y="316" text-anchor="middle">Operator</text>
        <text class="home-flow-sub" x="461" y="334" text-anchor="middle">panel, browser</text>
      </a>
      <a href="auto_tutorials/intro/30_after_the_session.html">
        <rect class="home-flow-pill" x="538" y="292" width="130" height="56" rx="28"/>
        <text class="home-flow-title small" x="603" y="316" text-anchor="middle">Saved</text>
        <text class="home-flow-sub" x="603" y="334" text-anchor="middle">BIDS files</text>
      </a>

      <line class="home-flow-link" x1="690" y1="190" x2="764" y2="190" marker-end="url(#home-flow-arrow)"/>
      <text class="home-flow-label" x="727" y="180" text-anchor="middle">OSC · LSL</text>
      <line class="home-flow-link" x1="768" y1="236" x2="694" y2="236" marker-end="url(#home-flow-arrow)"/>
      <text class="home-flow-label" x="729" y="254" text-anchor="middle">markers</text>

      <rect class="home-flow-node" x="768" y="160" width="170" height="100" rx="12"/>
      <text class="home-flow-title" x="853" y="194" text-anchor="middle">Feedback</text>
      <text class="home-flow-sub" x="853" y="216" text-anchor="middle">PsychoPy · Unity · Max</text>
      <text class="home-flow-sub" x="853" y="234" text-anchor="middle">a bar, a sound, a game</text>

      <line class="home-flow-link" x1="668" y1="320" x2="764" y2="320" marker-end="url(#home-flow-arrow)"/>
      <a href="viz/sessionreplay.html">
        <rect class="home-flow-node after" x="768" y="290" width="170" height="64" rx="12"/>
        <text class="home-flow-title small" x="853" y="316" text-anchor="middle">After the session</text>
        <text class="home-flow-sub" x="853" y="336" text-anchor="middle">replay · compare runs</text>
      </a>

      <path class="home-flow-loop" d="M938,210 H950 V430 H91 V274" marker-end="url(#home-flow-arrow)"/>
      <a href="latency.html">
        <text class="home-flow-label loop" x="480" y="458" text-anchor="middle">closed loop · 3 to 12 ms from a sample to its feedback (median)</text>
      </a>
    </svg>

    </section>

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
