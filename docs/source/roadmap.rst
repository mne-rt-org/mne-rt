.. _roadmap:

Roadmap
=======

MNE-RT runs the whole real-time loop for M/EEG: a stream comes in, is cleaned,
turned into features and judged, and the feedback goes out, every window, while
viewers show it and every window is saved. This page shows what is built and the
larger goals ahead: work that takes many pull requests, often new kinds of
signal or a new way to close the loop.

The goals are not in a fixed order, and they change as people join with the
hardware, data and knowledge a goal needs. Each one is split into pull requests
small enough to review; the ones open for help are on the
`issue tracker <https://github.com/mne-rt-org/mne-rt/issues>`__, and the roadmap
itself is discussed in `issue #3 <https://github.com/mne-rt-org/mne-rt/issues/3>`__.
Two rules hold for all of them: what can be computed before the session is, so a
window's cost stays bounded, and what cannot be computed exactly in time is
refused rather than approximated.

.. raw:: html

    <svg class="rm-tree" viewBox="0 0 960 1170" role="group" aria-labelledby="rm-tree-name" aria-describedby="rm-tree-desc">
    <title id="rm-tree-name">The MNE-RT roadmap</title>
    <desc id="rm-tree-desc">What is built: The loop: Streams and acquisition, 22 features, Artifact correction, Protocols and decoding; Seeing it: Live viewers, Operator panel; After it: Replay and comparison, Reports and BIDS, Latency, measured. What is ahead: New signals: Intracranial EEG, OPM-MEG, fNIRS, EEG-fMRI, Mobile and low-density EEG; Closing the loop: Closed-loop stimulation, Deep stimulation and stroke, Personalisation; Methods: Foundation models, Benchmarks and validation; Studies and clinic: Research, Clinical; Community: Interoperability, Open data and standards.</desc>
    <defs><linearGradient id="rm-brand" x1="0" x2="1"><stop offset="0" stop-color="#7a58b0"/><stop offset="1" stop-color="#2fb3c4"/></linearGradient></defs>
    <text class="rm-col" x="306" y="24">Area</text>
    <text class="rm-col" x="494" y="24">Work</text>
    <rect class="rm-leaf built" x="724" y="12" width="16" height="16" rx="4"/>
    <text class="rm-legend" x="746" y="25">built</text>
    <rect class="rm-leaf ahead" x="800" y="12" width="16" height="16" rx="4"/>
    <text class="rm-legend" x="822" y="25">ahead</text>
    <path class="rm-link built" d="M120,562 H138 V270 H156"/>
    <path class="rm-link ahead" d="M120,562 H138 V854 H156"/>
    <rect class="rm-root" x="8" y="538" width="112" height="48" rx="24"/>
    <text class="rm-root-text" x="64.0" y="568" text-anchor="middle">MNE-RT</text>
    <rect class="rm-branch built" x="156" y="250" width="112" height="40" rx="10"/>
    <text class="rm-title" x="212.0" y="268" text-anchor="middle">Built</text>
    <text class="rm-sub" x="212.0" y="283" text-anchor="middle">1.0 to 1.4</text>
    <rect class="rm-branch ahead" x="156" y="834" width="112" height="40" rx="10"/>
    <text class="rm-title" x="212.0" y="852" text-anchor="middle">Ahead</text>
    <text class="rm-sub" x="212.0" y="867" text-anchor="middle">after 1.4</text>
    <path class="rm-link built" d="M268,270 H287 V146 H306"/>
    <rect class="rm-group built" x="306" y="130" width="150" height="32" rx="17"/>
    <text class="rm-group-text" x="381.0" y="151" text-anchor="middle">The loop</text>
    <path class="rm-link built" d="M456,146 H475 V86 H494"/>
    <a href="get_started.html">
    <rect class="rm-leaf built" x="494" y="70" width="452" height="32" rx="9"/>
    <text class="rm-mark built" x="512" y="91" text-anchor="middle">✓</text>
    <text class="rm-title small" x="528" y="91">Streams and acquisition</text>
    <text class="rm-sub" x="932" y="91" text-anchor="end">LSL, mock players, markers</text>
    </a>
    <path class="rm-link built" d="M456,146 H475 V126 H494"/>
    <a href="api/modalities.html">
    <rect class="rm-leaf built" x="494" y="110" width="452" height="32" rx="9"/>
    <text class="rm-mark built" x="512" y="131" text-anchor="middle">✓</text>
    <text class="rm-title small" x="528" y="131">22 features</text>
    <text class="rm-sub" x="932" y="131" text-anchor="end">sensor and source space</text>
    </a>
    <path class="rm-link built" d="M456,146 H475 V166 H494"/>
    <a href="denoising.html">
    <rect class="rm-leaf built" x="494" y="150" width="452" height="32" rx="9"/>
    <text class="rm-mark built" x="512" y="171" text-anchor="middle">✓</text>
    <text class="rm-title small" x="528" y="171">Artifact correction</text>
    <text class="rm-sub" x="932" y="171" text-anchor="end">ASR, ORICA, LMS, GEDAI, Maxwell</text>
    </a>
    <path class="rm-link built" d="M456,146 H475 V206 H494"/>
    <a href="protocols.html">
    <rect class="rm-leaf built" x="494" y="190" width="452" height="32" rx="9"/>
    <text class="rm-mark built" x="512" y="211" text-anchor="middle">✓</text>
    <text class="rm-title small" x="528" y="211">Protocols and decoding</text>
    <text class="rm-sub" x="932" y="211" text-anchor="end">adaptive, sham, a live classifier</text>
    </a>
    <path class="rm-link built" d="M268,270 H287 V280 H306"/>
    <rect class="rm-group built" x="306" y="264" width="150" height="32" rx="17"/>
    <text class="rm-group-text" x="381.0" y="285" text-anchor="middle">Seeing it</text>
    <path class="rm-link built" d="M456,280 H475 V260 H494"/>
    <a href="visualization.html">
    <rect class="rm-leaf built" x="494" y="244" width="452" height="32" rx="9"/>
    <text class="rm-mark built" x="512" y="265" text-anchor="middle">✓</text>
    <text class="rm-title small" x="528" y="265">Live viewers</text>
    <text class="rm-sub" x="932" y="265" text-anchor="end">sixteen windows</text>
    </a>
    <path class="rm-link built" d="M456,280 H475 V300 H494"/>
    <a href="viz/operatorpanel.html">
    <rect class="rm-leaf built" x="494" y="284" width="452" height="32" rx="9"/>
    <text class="rm-mark built" x="512" y="305" text-anchor="middle">✓</text>
    <text class="rm-title small" x="528" y="305">Operator panel</text>
    <text class="rm-sub" x="932" y="305" text-anchor="end">and a remote page</text>
    </a>
    <path class="rm-link built" d="M268,270 H287 V394 H306"/>
    <rect class="rm-group built" x="306" y="378" width="150" height="32" rx="17"/>
    <text class="rm-group-text" x="381.0" y="399" text-anchor="middle">After it</text>
    <path class="rm-link built" d="M456,394 H475 V354 H494"/>
    <a href="viz/sessionreplay.html">
    <rect class="rm-leaf built" x="494" y="338" width="452" height="32" rx="9"/>
    <text class="rm-mark built" x="512" y="359" text-anchor="middle">✓</text>
    <text class="rm-title small" x="528" y="359">Replay and comparison</text>
    <text class="rm-sub" x="932" y="359" text-anchor="end">window by window, run by run</text>
    </a>
    <path class="rm-link built" d="M456,394 H475 V394 H494"/>
    <a href="auto_tutorials/intro/30_after_the_session.html">
    <rect class="rm-leaf built" x="494" y="378" width="452" height="32" rx="9"/>
    <text class="rm-mark built" x="512" y="399" text-anchor="middle">✓</text>
    <text class="rm-title small" x="528" y="399">Reports and BIDS</text>
    <text class="rm-sub" x="932" y="399" text-anchor="end">every window saved</text>
    </a>
    <path class="rm-link built" d="M456,394 H475 V434 H494"/>
    <a href="latency.html">
    <rect class="rm-leaf built" x="494" y="418" width="452" height="32" rx="9"/>
    <text class="rm-mark built" x="512" y="439" text-anchor="middle">✓</text>
    <text class="rm-title small" x="528" y="439">Latency, measured</text>
    <text class="rm-sub" x="932" y="439" text-anchor="end">on every method</text>
    </a>
    <path class="rm-link ahead" d="M268,854 H287 V616 H306"/>
    <rect class="rm-group ahead" x="306" y="600" width="150" height="32" rx="17"/>
    <text class="rm-group-text" x="381.0" y="621" text-anchor="middle">New signals</text>
    <path class="rm-link ahead" d="M456,616 H475 V536 H494"/>
    <a href="#intracranial-eeg">
    <rect class="rm-leaf ahead" x="494" y="520" width="452" height="32" rx="9"/>
    <text class="rm-mark ahead" x="512" y="541" text-anchor="middle">○</text>
    <text class="rm-title small" x="528" y="541">Intracranial EEG</text>
    <text class="rm-sub" x="932" y="541" text-anchor="end">sEEG, ECoG, DBS</text>
    </a>
    <path class="rm-link ahead" d="M456,616 H475 V576 H494"/>
    <a href="#opm-meg">
    <rect class="rm-leaf ahead" x="494" y="560" width="452" height="32" rx="9"/>
    <text class="rm-mark ahead" x="512" y="581" text-anchor="middle">○</text>
    <text class="rm-title small" x="528" y="581">OPM-MEG</text>
    <text class="rm-sub" x="932" y="581" text-anchor="end">wearable MEG</text>
    </a>
    <path class="rm-link ahead" d="M456,616 H475 V616 H494"/>
    <a href="#fnirs">
    <rect class="rm-leaf ahead" x="494" y="600" width="452" height="32" rx="9"/>
    <text class="rm-mark ahead" x="512" y="621" text-anchor="middle">○</text>
    <text class="rm-title small" x="528" y="621">fNIRS</text>
    <text class="rm-sub" x="932" y="621" text-anchor="end">and hybrid EEG + fNIRS</text>
    </a>
    <path class="rm-link ahead" d="M456,616 H475 V656 H494"/>
    <a href="#eeg-fmri">
    <rect class="rm-leaf ahead" x="494" y="640" width="452" height="32" rx="9"/>
    <text class="rm-mark ahead" x="512" y="661" text-anchor="middle">○</text>
    <text class="rm-title small" x="528" y="661">EEG-fMRI</text>
    <text class="rm-sub" x="932" y="661" text-anchor="end">artefacts and bimodal feedback</text>
    </a>
    <path class="rm-link ahead" d="M456,616 H475 V696 H494"/>
    <a href="#mobile-and-low-density-eeg">
    <rect class="rm-leaf ahead" x="494" y="680" width="452" height="32" rx="9"/>
    <text class="rm-mark ahead" x="512" y="701" text-anchor="middle">○</text>
    <text class="rm-title small" x="528" y="701">Mobile and low-density EEG</text>
    <text class="rm-sub" x="932" y="701" text-anchor="end">few channels, small computers</text>
    </a>
    <path class="rm-link ahead" d="M268,854 H287 V790 H306"/>
    <rect class="rm-group ahead" x="306" y="774" width="150" height="32" rx="17"/>
    <text class="rm-group-text" x="381.0" y="795" text-anchor="middle">Closing the loop</text>
    <path class="rm-link ahead" d="M456,790 H475 V750 H494"/>
    <a href="#closed-loop-stimulation">
    <rect class="rm-leaf ahead" x="494" y="734" width="452" height="32" rx="9"/>
    <text class="rm-mark ahead" x="512" y="755" text-anchor="middle">○</text>
    <text class="rm-title small" x="528" y="755">Closed-loop stimulation</text>
    <text class="rm-sub" x="932" y="755" text-anchor="end">TMS, tES, DBS, sound</text>
    </a>
    <path class="rm-link ahead" d="M456,790 H475 V790 H494"/>
    <a href="#deep-non-invasive-stimulation-and-stroke">
    <rect class="rm-leaf ahead" x="494" y="774" width="452" height="32" rx="9"/>
    <text class="rm-mark ahead" x="512" y="795" text-anchor="middle">○</text>
    <text class="rm-title small" x="528" y="795">Deep stimulation and stroke</text>
    <text class="rm-sub" x="932" y="795" text-anchor="end">temporal interference, recovery</text>
    </a>
    <path class="rm-link ahead" d="M456,790 H475 V830 H494"/>
    <a href="#personalisation">
    <rect class="rm-leaf ahead" x="494" y="814" width="452" height="32" rx="9"/>
    <text class="rm-mark ahead" x="512" y="835" text-anchor="middle">○</text>
    <text class="rm-title small" x="528" y="835">Personalisation</text>
    <text class="rm-sub" x="932" y="835" text-anchor="end">individual bands, optimised settings</text>
    </a>
    <path class="rm-link ahead" d="M268,854 H287 V904 H306"/>
    <rect class="rm-group ahead" x="306" y="888" width="150" height="32" rx="17"/>
    <text class="rm-group-text" x="381.0" y="909" text-anchor="middle">Methods</text>
    <path class="rm-link ahead" d="M456,904 H475 V884 H494"/>
    <a href="#foundation-models">
    <rect class="rm-leaf ahead" x="494" y="868" width="452" height="32" rx="9"/>
    <text class="rm-mark ahead" x="512" y="889" text-anchor="middle">○</text>
    <text class="rm-title small" x="528" y="889">Foundation models</text>
    <text class="rm-sub" x="932" y="889" text-anchor="end">pretrained EEG encoders</text>
    </a>
    <path class="rm-link ahead" d="M456,904 H475 V924 H494"/>
    <a href="#benchmarks-and-validation">
    <rect class="rm-leaf ahead" x="494" y="908" width="452" height="32" rx="9"/>
    <text class="rm-mark ahead" x="512" y="929" text-anchor="middle">○</text>
    <text class="rm-title small" x="528" y="929">Benchmarks and validation</text>
    <text class="rm-sub" x="932" y="929" text-anchor="end">ground truth, in CI</text>
    </a>
    <path class="rm-link ahead" d="M268,854 H287 V998 H306"/>
    <rect class="rm-group ahead" x="306" y="982" width="150" height="32" rx="17"/>
    <text class="rm-group-text" x="381.0" y="1003" text-anchor="middle">Studies and clinic</text>
    <path class="rm-link ahead" d="M456,998 H475 V978 H494"/>
    <a href="#research">
    <rect class="rm-leaf ahead" x="494" y="962" width="452" height="32" rx="9"/>
    <text class="rm-mark ahead" x="512" y="983" text-anchor="middle">○</text>
    <text class="rm-title small" x="528" y="983">Research</text>
    <text class="rm-sub" x="932" y="983" text-anchor="end">controls, displays, paradigms</text>
    </a>
    <path class="rm-link ahead" d="M456,998 H475 V1018 H494"/>
    <a href="#clinical">
    <rect class="rm-leaf ahead" x="494" y="1002" width="452" height="32" rx="9"/>
    <text class="rm-mark ahead" x="512" y="1023" text-anchor="middle">○</text>
    <text class="rm-title small" x="528" y="1023">Clinical</text>
    <text class="rm-sub" x="932" y="1023" text-anchor="end">monitoring indices, presets</text>
    </a>
    <path class="rm-link ahead" d="M268,854 H287 V1092 H306"/>
    <rect class="rm-group ahead" x="306" y="1076" width="150" height="32" rx="17"/>
    <text class="rm-group-text" x="381.0" y="1097" text-anchor="middle">Community</text>
    <path class="rm-link ahead" d="M456,1092 H475 V1072 H494"/>
    <a href="#interoperability">
    <rect class="rm-leaf ahead" x="494" y="1056" width="452" height="32" rx="9"/>
    <text class="rm-mark ahead" x="512" y="1077" text-anchor="middle">○</text>
    <text class="rm-title small" x="528" y="1077">Interoperability</text>
    <text class="rm-sub" x="932" y="1077" text-anchor="end">BrainFlow, OpenViBE, Unity, NWB</text>
    </a>
    <path class="rm-link ahead" d="M456,1092 H475 V1112 H494"/>
    <a href="#open-data-and-standards">
    <rect class="rm-leaf ahead" x="494" y="1096" width="452" height="32" rx="9"/>
    <text class="rm-mark ahead" x="512" y="1117" text-anchor="middle">○</text>
    <text class="rm-title small" x="528" y="1117">Open data and standards</text>
    <text class="rm-sub" x="932" y="1117" text-anchor="end">a BIDS extension, a paper</text>
    </a>
    </svg>

What is built
-------------

A session runs from the amplifier to the feedback in one API. Data arrive over
LSL, or from a mock player that replays a recording, so everything can be tried
without hardware. Each window is cleaned (ASR, online ICA, adaptive LMS, GEDAI or
Maxwell filtering), turned into one or more of 22 features in sensor or source
space, and judged by a protocol, from fixed and adaptive thresholds to
staircases, reinforcement learning and sham, or by a live classifier. Sixteen
viewers and an operator panel, also readable in a browser on another computer,
show the session as it runs. Afterwards a session is replayed window by window,
a subject's runs are compared, and everything is saved in BIDS with a report.
The time each method takes is measured and published. :doc:`whats_new` lists
the changes release by release.

New signals
-----------

Intracranial EEG
^^^^^^^^^^^^^^^^
Stereo-EEG, ECoG and DBS recordings reach places scalp EEG cannot, at sampling
rates of one to four kilohertz, and are where closed-loop work in epilepsy and
movement disorders happens. MNE-RT will treat these contacts as channels of
their own, with their scales and units, and refuse the features that need a
scalp montage. References will follow the electrode shafts (bipolar, within a
shaft, or to white matter), contacts will be placed on the brain with their
anatomical labels so a region can be targeted by name, and high-gamma power,
high-frequency oscillations and interictal spikes will be detected as the data
arrive. MNE's own sEEG and ECoG datasets will be the examples.

OPM-MEG
^^^^^^^
Optically pumped magnetometers make MEG wearable: the sensors sit on the head,
so people can move, and children and patients can be recorded who could not sit
still in a cryogenic helmet. Their recordings carry fields that a conventional
MEG room does not remove. MNE-RT will use MNE's OPM support rather than its own:
the homogeneous field correction is fitted on the baseline and applied to each
window, the sensors' movement is tracked, and windows are flagged, or the
correction refused, where it cannot be done in time. An example will run on
MNE's public OPM data.

fNIRS
^^^^^
Functional near-infrared spectroscopy measures blood oxygenation through the
scalp. It is quiet, portable and tolerant of movement, which makes it a common
choice for neurofeedback outside the lab, but it arrives as light intensity at a
few samples per second and lags neural activity by several seconds. MNE-RT will
convert intensity to optical density and to HbO and HbR as data arrive, with
short-channel regression for the scalp's blood flow. Signal quality will be
checked online (the scalp coupling index), and features will be fitted to its
slow time scale. EEG and fNIRS will run in one session at their own rates, with
their features combined into one feedback value.

EEG-fMRI
^^^^^^^^
Recording EEG inside the scanner joins the temporal precision of EEG to the
spatial precision of fMRI, and lets each guide the other's feedback. The price
is artefacts larger than the brain signal: the gradient artefact, locked to
every slice, and the pulse artefact, locked to the heartbeat. MNE-RT will
correct both as the scanner runs, from the scanner's triggers and from R-peaks
found online. It will take fMRI feedback from OpenNFT, one value per volume, and
combine it with EEG features from window to window. This work starts from a
contributor's corrections and needs people who run EEG-fMRI to check it.

Mobile and low-density EEG
^^^^^^^^^^^^^^^^^^^^^^^^^^
Many studies, and most uses outside the lab, run on a few dry electrodes, a
headband or an ear piece, and on a laptop or a small board instead of a
workstation. MNE-RT will support montages of one to eight channels. Features
that need more channels, or a head model, will refuse and say why. It will also
detect movement artefacts, using an accelerometer where the headset streams one,
and handle the layouts and references of ear-EEG. Which features keep up on a
Raspberry Pi or a Jetson, and how fast, will be measured and published like the
rest of the latency page.

Closing the loop
----------------

Closed-loop stimulation
^^^^^^^^^^^^^^^^^^^^^^^
Stimulating the brain at the right moment, in a given state or at a given phase
of an oscillation, can change what the stimulation does. MNE-RT will drive
stimulators through a safety layer first: rate and refractory limits, a cap on
pulses, a kill switch, sham, and a log of every pulse. On top of it come TMS
triggered by brain state with MEPs measured from EMG, transcranial electrical
stimulation at the person's own frequencies, adaptive DBS on local field
potentials, and sounds timed to slow oscillations in sleep. Each pulse is saved
with its reason and timing. Where sub-millisecond timing is needed, MNE-RT
decides and a dedicated timing system delivers the pulse.

Deep non-invasive stimulation and stroke
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Temporal interference stimulation reaches deep structures such as the striatum
or the hippocampus without surgery: two kilohertz currents interfere, and only
their slow difference stimulates. Combining it with EEG opens closed-loop deep
stimulation. MNE-RT will drive it, behind the same safety layer, from brain
state or from the phase of a motor-learning task. It will check that the EEG
recorded during stimulation is usable, and take the target from an electric-field
model so that stimulation and feedback address the same region. For stroke
rehabilitation, it will compute markers of motor recovery live (the balance
between the hemispheres, the affected side's activity during movement, the
coupling of brain and muscle) and follow a patient's recovery over weeks.

Personalisation
^^^^^^^^^^^^^^^
People's rhythms differ: alpha peaks anywhere from about 8 to 12 Hz, and a fixed
band can miss a person's own. MNE-RT will find each person's peak frequencies on
the baseline and centre the feedback bands on them. Across runs, it will choose
a protocol's or a stimulation's settings by Bayesian optimisation towards a
stated outcome, logging every choice. Decoders will keep learning during a
session, within a bounded cost per window and with a way back, and carry over
to the next session or the next person after recentring on their baseline.

Methods
-------

Foundation models
^^^^^^^^^^^^^^^^^
Large models pretrained on thousands of hours of EEG learn representations that
transfer across people and tasks, and could shorten the calibration a decoder
needs. MNE-RT will use them through maintained packages rather than its own
code: a pretrained encoder, frozen, with a small head fitted on the calibration
run. A model expects its own channels, sampling rate and window length, so the
data are mapped to it before the session, and a model is refused when it cannot
be mapped exactly or cannot run within the window. Inference will run on CPU or
GPU, and a model can be fine-tuned between sessions on a person's saved data.
Each model's licence is checked, and an example compares one against a classic
decoder, saying plainly where it does not help.

Benchmarks and validation
^^^^^^^^^^^^^^^^^^^^^^^^^
A real-time result is only as good as the evidence that it is right. Each
feature will be checked against simulated signals whose answer is known, across
noise levels, window lengths and channel counts, and against the offline result
MNE and its companion packages give on the same data. Decoders will be scored
on public BCI datasets through MOABB, run causally as a session would run them.
Artifact corrections will be scored on recordings with known artefacts added.
The loop's latency will be checked in continuous integration, so a change that
slows it down fails before it is merged.

Studies and clinic
------------------

Research
^^^^^^^^
A neurofeedback or BCI study needs more than the loop. MNE-RT will add a display
for the participant, apart from the operator's, with visual or auditory
feedback. It will add yoked sham, where a participant sees another's feedback,
the control most trials use, and put the CRED-nf reporting checklist in the
session report. Learning curves will follow a participant across sessions.
Custom features will be registered without subclassing, and BCI paradigms such
as SSVEP and P300 will have decoders of their own. Further on come hyperscanning
(two people in one session, with inter-brain synchrony as a feature) and
peripheral signals such as breathing, heart-rate variability and pupil size.

Clinical
^^^^^^^^
In the clinic, real-time EEG is for monitoring as much as for feedback. MNE-RT
will add the indices used in neonatal and intensive care (amplitude-integrated
EEG, spectral edge frequency, burst suppression), online seizure detection with
an alarm, and causal sleep staging. Established protocols, such as SMR and
theta/beta training, will come as presets with their references and an example
each. Saving will de-identify the data and keep an audit trail of every setting
changed. MNE-RT is for research and is not a medical device.

Community
---------

Interoperability
^^^^^^^^^^^^^^^^
MNE-RT should fit into the setups labs already have. BrainFlow will bring the
boards it supports, from OpenBCI to Muse, without an LSL app in between, and
bridges will connect OpenViBE and Timeflux, so their streams come in and MNE-RT's
features go out on one clock. Feedback clients for Unity and PsychoPy will
receive MNE-RT's feedback, each with an example to start from. Sessions will
also be saved as NWB next to BIDS.

Open data and standards
^^^^^^^^^^^^^^^^^^^^^^^
Neurofeedback studies are hard to compare when each lab saves its sessions its
own way. MNE-RT's session files already hold each window's features,
thresholds, rewards and protocol state. They will be proposed, with the BIDS
community, as a BIDS extension for neurofeedback. A shared dataset of example
sessions, simulated and, with consent, real, will go on OpenNeuro for the
examples and the benchmarks. A methods paper will describe the package and its
benchmarks, so it can be cited.
