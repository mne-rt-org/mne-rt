.. _denoising:

Artifact Correction
===================

This page is the reference for the artifact correction methods, selected with
``artifact_correction=`` on :class:`~mne_rt.RTStream` or ``--artifact-correction``
on the :doc:`command line <cli>`. The tutorials show them at work on simulated
artifacts: :ref:`bad channels and windows <tut-bad-channels-windows>`,
:ref:`eye blinks <tut-eye-blinks>` and :ref:`bursts <tut-bursts-asr>`.

.. contents:: Methods
   :local:
   :depth: 1

----

.. _denoising-lms:

Adaptive LMS filter
-------------------

**Class:** :class:`mne_rt.tools.AdaptiveLMSFilter`

The Least Mean Squares (LMS) algorithm
:footcite:p:`widrow1988adaptive` is a stochastic gradient-descent adaptive filter
designed to cancel a reference signal (e.g., an EOG or ECG channel) from
the M/EEG data channels.

**Model.** For channel :math:`i` at time :math:`t`, the cleaned signal is:

.. math::

   y_i(t) = x_i(t) - \mathbf{w}_i(t)^\top \mathbf{r}(t)

where :math:`x_i(t)` is the raw sample, :math:`\mathbf{r}(t) \in \mathbb{R}^q`
is the reference signal vector (possibly delayed copies of the artefact channel),
and :math:`\mathbf{w}_i(t)` is the adaptive weight vector.

**Weight update** (Widrow–Hoff rule):

.. math::

   \mathbf{w}_i(t+1) = \mathbf{w}_i(t) + \mu\, y_i(t)\, \mathbf{r}(t)

where :math:`\mu > 0` is the step size (learning rate).  The algorithm
converges when the cross-correlation between :math:`\mathbf{r}(t)` and the
residual :math:`y_i(t)` reaches zero — i.e., when the filter has learned to
predict the artifact contribution in channel :math:`i` from the reference.

**Normalised step.** The step is divided by the reference's power, its
running average :math:`\bar{P}(t)` (time constant ``power_window``, 5 s) plus
its current value:

.. math::

   \mu(t) = \frac{\mu_0}{\bar{P}(t) + \|\mathbf{r}(t)\|^2},
   \qquad 0 < \mu_0 \le 1

so :math:`\mu_0` (``mu``, 0.05 by default) does not depend on the data's
units, and the filter stays stable when an artifact is much larger than usual.
Between artifacts, when the reference holds only noise, the running average
keeps the steps small, so what was learned on one blink is kept for the next.
In a session the weights carry from window to window, adapting once on each
sample.

**When to use.** Best suited for ocular (EOG) or cardiac (ECG) artifacts
when a clean reference channel is available.  Requires no calibration
baseline — the filter adapts online from sample 1.

----

.. _denoising-orica:

ORICA — Online Recursive ICA
-----------------------------

**Class:** :class:`mne_rt.tools.ORICA`

ORICA :footcite:p:`choi2005blind` is an online (sample-recursive) variant of
Independent Component Analysis (ICA) :footcite:p:`bell1995information` that
continuously updates the unmixing matrix :math:`\mathbf{W}` as new data arrive.

**ICA model.** EEG is assumed to be a linear mixture of independent sources:

.. math::

   \mathbf{x}(t) = \mathbf{A}\, \mathbf{s}(t),
   \quad \mathbf{s}(t) = \mathbf{W}\, \mathbf{x}(t)

where :math:`\mathbf{A} \in \mathbb{R}^{p \times p}` is the mixing matrix,
:math:`\mathbf{W} = \mathbf{A}^{-1}` is the unmixing matrix, and
:math:`\mathbf{s}(t)` are the independent components (ICs).

**Whitening.** The data are first whitened with their exponentially weighted
covariance :math:`\mathbf{C}`, estimated from the calibration data and then
updated block by block with the forgetting factor ``forgetfac``. With
``n_components`` below the channel count, only the strongest principal
components are kept: ICA needs about :math:`20 n^2` samples to separate
:math:`n` sources, so with many channels and a short baseline fewer components
separate better.

**Unmixing update.** On whitened data :math:`\mathbf{y} = \mathbf{W}\mathbf{z}`,
each block of samples moves :math:`\mathbf{W}` along the extended-infomax
natural gradient :footcite:p:`bell1995information`:

.. math::

   \mathbf{W} \leftarrow \mathbf{W} + \eta\,
   \bigl[\mathbf{I} - \mathbf{K}\tanh(\mathbf{y})\mathbf{y}^\top
   - \mathbf{y}\mathbf{y}^\top\bigr]\,\mathbf{W}

where :math:`\mathbf{K}` is diagonal, :math:`+1` for super-Gaussian
components (blinks, spikes) and :math:`-1` for sub-Gaussian ones (rhythms),
estimated as it goes. :math:`\mathbf{W}` is then made orthogonal again.
:meth:`~mne_rt.tools.ORICA.fit` runs this over the baseline in shuffled blocks
(step 0.1); :meth:`~mne_rt.tools.ORICA.partial_fit` keeps it adapting during
the session with a small step (0.03), so slow changes are followed without
losing what was learned.

**Artifact removal.** The components whose sensor map correlates with the
blink template (:meth:`~mne_rt.RTStream.get_blink_template`) above a threshold
are subtracted from the data:

.. math::

   \hat{\mathbf{x}}(t) = \mathbf{x}(t) - \sum_{i \in \text{blink}}
   \mathbf{a}_i\, s_i(t)

where :math:`\mathbf{a}_i` is component :math:`i`'s map and :math:`s_i(t)` its
time course.

**In a session.** With ``artifact_correction="orica"``,
:meth:`~mne_rt.RTStream.record_main` fits ORICA on the baseline, keeping as
many components as the baseline supports, adapts it on each new sample in
blocks of ``block_size`` (whatever the window step), and removes the
components matching the blink template (threshold 0.7). It refuses to start
without a template or with a baseline shorter than four blocks.

**When to use.** Blink removal without a reference channel, when a baseline
with blinks has been recorded. Because :math:`\mathbf{W}` keeps adapting,
ORICA follows slow changes such as electrode drift.

----

.. _denoising-gedai:

GEDAI — GED-based Artifact Isolation
--------------------------------------

**Class:** :class:`mne_rt.tools.GEDAIDenoiser`

.. important::
   **License notice.** mne-rt itself is BSD-3-Clause, but
   :class:`~mne_rt.tools.AdaptiveMultibandGEDAIDenoiser` (``multiband=True``
   / ``"causal"`` below) depends on the
   `gedai <https://pypi.org/project/gedai/>`_ package, which is distributed
   under the `PolyForm Noncommercial License 1.0.0
   <https://polyformproject.org/licenses/noncommercial/1.0.0>`_. That license
   restricts use to noncommercial purposes, and the underlying GEDAI
   algorithm is patent-pending with no commercial patent grant included.
   ``gedai`` is an opt-in extra — ``pip install "mne-rt[gedai]"`` — and is not
   installed by default or by ``mne-rt[full]``;
   :class:`~mne_rt.tools.GEDAIDenoiser` does not use it. **Commercial use of the
   adaptive multiband GEDAI feature is not covered by mne-rt's permissive license.**
   See the "License" section of the project README for details.

GEDAI uses Generalized Eigendecomposition (GED) :footcite:p:`cohen2022tutorial` to find
spatial filters that maximally separate brain signal from broadband activity,
optionally anchored to a leadfield-derived forward model :footcite:p:`ros2025return`.

**GED formulation.** MNE-RT uses a *band-vs-broadband* formulation.
Let :math:`\mathbf{R}_\text{band}` be the covariance of the band-limited signal
(e.g. 8–30 Hz for alpha/beta) and :math:`\mathbf{R}_\text{broad}` be the
broadband covariance.  The GED solves:

.. math::

   \mathbf{R}_\text{band}\,\mathbf{W} =
   \mathbf{R}_\text{broad}\,\mathbf{W}\,\boldsymbol{\Lambda}

The columns of :math:`\mathbf{W}` are spatial filters and the eigenvalues
:math:`\lambda_k = \mathbf{w}_k^\top \mathbf{R}_\text{band}\, \mathbf{w}_k \;/\;
\mathbf{w}_k^\top \mathbf{R}_\text{broad}\, \mathbf{w}_k`
express the *band-to-broadband power ratio* along each filter direction.

**Eigenvalue interpretation.**  Filters are sorted by :math:`\lambda_k`
in **descending** order:

* **Large** :math:`\lambda_k` — high band/broadband ratio → **brain-like**
  (targeted oscillation dominant).
* **Small** :math:`\lambda_k` — low band/broadband ratio → **non-brain**
  (broadband, artifact-like).

**Artifact isolation.** :class:`~mne_rt.tools.GEDAIDenoiser` removes the
components whose activation pattern matches a known artifact map, a blink
template in a session (:meth:`~mne_rt.tools.GEDAIDenoiser.find_artifact_components`),
and back-projects the rest:

.. math::

   \hat{\mathbf{X}} = \mathbf{A}_{\text{kept}}\,\mathbf{W}_{\text{kept}}^\top \mathbf{X}

On simulated blinks, fitted in the alpha band (8-13 Hz), it leaves about 13 %
of them. A broad band matches many components to the template, and removes
brain activity with them. Removing the components with the smallest or largest
eigenvalues (:meth:`~mne_rt.tools.GEDAIDenoiser.find_noise_components`) is
deprecated: those are fixed at calibration, so they miss artifacts that come
later, and remove brain activity. The published, per-window GEDAI is the
delayed Haar multiband mode below, from the ``gedai`` package.

**Leadfield incorporation.** When a forward model is available
(:meth:`~mne_rt.tools.GEDAIDenoiser.fit_from_leadfield`), GEDAI replaces
:math:`\mathbf{R}_\text{band}` with the leadfield outer product
:math:`\mathbf{L}\mathbf{L}^\top`, directly constraining filters to be
consistent with neural generators.

**Delayed Haar multiband mode.**
:class:`mne_rt.tools.AdaptiveMultibandGEDAIDenoiser`
(``fit_gedai(multiband="causal")`` or ``multiband=True``) uses FIR kernels
obtained from pyGEDAI's actual Haar MODWT reconstruction, rather than
Butterworth crossovers. Every retained band is
shifted to the same causal delay, preserving their relative phase, and only
retained, cleaned bands are summed. Bands whose upper edge is at or below
``wavelet_low_cutoff`` are excluded entirely: no low-frequency residual is
added back. This dyadic wavelet cutoff is not a brick-wall frequency filter.

The default is **six cycles per band**. Automatic level selection includes
baseline length, and epoch sizes reuse pyGEDAI's adaptive parameter helper.
Each active band's covariance uses a finite trailing epoch rather than an
EMA with an unbounded tail. A chunk updates the covariance and its spatial
projection; single-sample chunks do not erase the covariance.
``refit=True`` can re-solve the spatial filters independently of
``update_covariance``. At a 0.5 Hz cutoff and a 20-second baseline, the
slowest retained epoch is 15.36 seconds at 200 Hz or 12 seconds at 256 Hz.

The default ``prefilter_mode="none"`` skips standalone prefilters and leaves
low-frequency removal to wavelet-band exclusion; broadband GEDAI sees the raw
low-frequency drift before wavelet exclusion. If the recording drifts strongly
(a DC-coupled amplifier without a hardware high-pass), ``prefilter_mode="lowcut"``
keeps the drift out of the broadband pass, for about 1 s more delay (2.0 s in
all at 256 Hz). With ``prefilter_mode="reference"``,
the broadband pass includes the input 0.1 Hz Haar prefilter, the low-cut
prefilter, and the broadband model's own 0.1 Hz prefilter, matching pyGEDAI's
unfiltered-input path. Broadband SENSAI calibration uses overlapping one-second
epochs; per-wavelet calibration uses non-overlapping epochs.
``broadband_pass=False`` disables broadband cleaning and, in ``"reference"``
mode, its additional prefilters while retaining band exclusion (and the initial
0.1 Hz prefilter). In ``RTStream.fit_gedai``, use ``causal_broadband_pass=False``
to select this wavelet-only configuration and recalibrate its per-band SENSAI
sensitivities.

**Latency is explicit.** Symmetric Haar reconstruction needs future context
relative to its output timestamp. The streaming implementation obtains that
context by delaying output, never by reading future acquisition chunks.
The fixed delay is available as
:attr:`~mne_rt.tools.AdaptiveMultibandGEDAIDenoiser.delay_samples` and
:attr:`~mne_rt.tools.AdaptiveMultibandGEDAIDenoiser.latency`.
Input sample index ``t`` produces output corresponding to
``t - delay_samples``. Startup output includes delayed calibration history.
With the default broadband pass and ``prefilter_mode="none"``, a 0.5 Hz cutoff,
and a 20-second baseline, the delay is 1.275 seconds at 200 Hz and
0.99609375 seconds at 256 Hz (255 samples). With ``prefilter_mode="reference"``,
the delay is 12.78 seconds at 200 Hz and 17.984375 seconds at 256 Hz.
This excludes computation time and is not near-zero-latency processing.

``RTStream.record_main`` feeds causal GEDAI only previously unseen timestamped
samples in chunks of at most 50 ms. Overlapping analysis windows are assembled
from cleaned output, not passed repeatedly through the stateful filters.
Startup calibration-history output is discarded; feedback begins once a full
cleaned analysis window is available. Window and marker timestamps refer to the
delayed source samples. Missing input samples stop acquisition with an explicit
error rather than silently joining discontinuous history.

For example::

    nf.fit_gedai(
        multiband="causal",
        cycles_per_wavelet=6,
        causal_wavelet_low_cutoff=0.5,
    )
    print(nf.gedai.latency)

For the low-delay, wavelet-only configuration::

    nf.fit_gedai(
        multiband="causal",
        shrinkage=0.05,
        cycles_per_wavelet=6,
        causal_wavelet_low_cutoff=1.0,
        causal_prefilter_mode="none",
        causal_broadband_pass=False,
    )

**Optional Haar prefilter cascades.** The default
``causal_prefilter_mode="none"`` skips standalone prefilters entirely;
ignored wavelet bands are still excluded from output. In this mode,
broadband GEDAI sees low-frequency activity before wavelet exclusion.
``"lowcut"`` adds one Haar highpass at the requested cutoff, and
``"reference"`` retains the original pyGEDAI prefilter cascade (at the cost
of a much longer delay). Calibration follows the selected cascade, so
changing modes requires refitting. These modes are not claims of offline
pyGEDAI equivalence.

At a 1 Hz cutoff, the ``"lowcut"`` / ``"none"`` fixed delays are respectively
1.270 / 0.635 seconds at 200 Hz, 0.9921875 / 0.49609375 seconds at 256 Hz,
and 1.020 / 0.510 seconds at 500 Hz (for a sufficiently long baseline).
Changing cycles from six to four or two shortens covariance epochs, not
these kernel delays when the retained bands are unchanged. Upsampling
adds no signal information and requires its own resampling delay and
computation to be accounted for.

**Causal SENSAI calibration.** The default ``n_artifact="auto"`` uses
pyGEDAI's SENSAI optimizer, not a fixed component count or an eigenvalue
heuristic. During ``fit``, each Haar baseline band is divided into epochs
using ``cycles_per_wavelet`` at the band's lower frequency (half the upper
edge for the lowest band), with at least as many samples as channels when
the baseline permits. Only complete epochs are used, or the available
baseline if shorter than one epoch. Physical data and reference covariance
scales are retained without unit-power normalization.

For every calibration epoch, the generalized eigenproblem is
:math:`C_b w = \lambda R w`, with the same regularized reference used
online. SENSAI chooses the threshold maximizing signal subspace similarity
minus three times noise subspace similarity, using pyGEDAI's EEG scoring
convention and up to three reference principal components. It searches
sensitivity values using pyGEDAI's frequency-dependent bounds and default
tolerance. Scoring and optimization are delegated to the installed pyGEDAI
version; this module does not modify its SENSAI objective or optimizer.
Record that dependency version for reproducibility and refit after upgrading.
Historical benchmark results obtained with a different SENSAI implementation
are not accuracy guarantees for this pipeline.
The fitted sensitivity :math:`s_b` stays fixed until refitting.
For each local covariance spectrum, :math:`p_{98,b}(t)` is recalculated
as the 98th percentile of :math:`\log|\lambda| + 100` over nonzero absolute
eigenvalues. The current cutoff is

.. math::

   \theta_b(t) = \exp\left(\frac{105-s_b}{100}p_{98,b}(t) - 100\right).

Streaming rejects absolute eigenvalues at or above :math:`\theta_b(t)`.
The eigenvalue cutoff is not frozen to its calibration value.
The calibration cutoffs are available through
:attr:`~mne_rt.tools.AdaptiveMultibandGEDAIDenoiser.eigenvalue_thresholds`.
The last used adaptive cutoffs are available through
:attr:`~mne_rt.tools.AdaptiveMultibandGEDAIDenoiser.current_eigenvalue_thresholds`.
There is no clean ground-truth input to calibration. A zero-variance
baseline band cannot be calibrated; a warning is emitted and automatic
rejection is disabled for that band until refitting.

**Selection overrides.** A supplied artifact template takes precedence
over automatic selection in the direct denoiser API. ``RTStream`` uses SENSAI
for multiband GEDAI and does not implicitly pass an existing blink template.
An explicit integer ``n_artifact`` retains
fixed-count selection: the largest eigenvalues are rejected in leadfield
mode (excess power relative to the model), and the smallest are rejected
in band-filter mode (least band-specific). ``n_artifact=0`` without a
template disables component rejection, but not the prefilters, output delay,
or sub-cutoff band exclusion. Fixed positive counts can remove clean
activity. Without a leadfield, automatic SENSAI uses the baseline broadband
covariance as its signal reference, so its validity depends on the
baseline being representative; it is not a theoretical brain reference.

The uncleaned Haar reconstruction matches pyGEDAI after alignment, away
from recording boundaries. Spatial cleaning still differs: offline pyGEDAI
blends two half-epoch-shifted, cosine-weighted reconstructions, whereas this
streaming implementation uses one projection from a trailing covariance
epoch per acquired chunk. This remaining difference is intentional; an
offline future-containing epoch is not available at the current output time.
SENSAI does not guarantee preservation of every clean source, and processing
deadlines and denoising quality should be checked for the intended montage
and hardware. A target Pearson correlation is not guaranteed.

**When to use.** Most powerful when a resting-state baseline is available
and the artifact has a stable spatial signature (cardiac, powerline).
Requires a calibration recording (``fit_from_raw()`` uses the first N seconds).

----

.. _denoising-asr:

ASR — Artifact Subspace Reconstruction
---------------------------------------

**Class:** :class:`mne_rt.tools.ASRDenoiser`

ASR :footcite:p:`mullen2015real` learns the statistics of a clean baseline,
then, in each new window, finds the directions in which the data are far
stronger than they ever were in it, and replaces the activity in those
directions by what the clean directions predict.

**Calibration.** The baseline is cut into overlapping windows of length
:math:`T_{\mathrm{win}}`, and those with the most power (the top
``max_dropout_fraction``) are dropped. The mean covariance of the others,
:math:`\mathbf{C}_0 = \mathbf{V}_0\,\mathrm{diag}(d_k)\,\mathbf{V}_0^\top`,
gives the mixing matrix :math:`\mathbf{M} = \mathbf{C}_0^{1/2}`. In each
window, the RMS of each component :math:`\mathbf{V}_0^\top\mathbf{x}` is
measured; its median :math:`\mu_k` and robust spread :math:`\sigma_k` (from
the median absolute deviation) set the threshold matrix

.. math::

   \mathbf{T} = \mathrm{diag}(\mu_k + c\,\sigma_k)\,\mathbf{V}_0^\top

where :math:`c` is ``cutoff`` (default 20).

**Cleaning (online).** For each window :math:`\mathbf{X}`, with covariance
:math:`\mathbf{C} = \mathbf{V}\mathbf{D}\mathbf{V}^\top`:

1. Component :math:`j` of the window is an artifact when its variance
   :math:`D_j` exceeds :math:`\lVert\mathbf{T}\mathbf{v}_j\rVert^2`, the
   calibration's threshold in its direction. At most ``max_dims`` of the
   channels are, the weakest components always being kept.
2. With :math:`\mathbf{K}` the diagonal of kept components, the window is
   reconstructed as

   .. math::

      \hat{\mathbf{X}} = \mathbf{M}\,
      \bigl(\mathbf{K}\mathbf{V}^\top\mathbf{M}\bigr)^{+}\,
      \mathbf{V}^\top\mathbf{X}

   so the artifact directions are filled in from the clean ones, as the
   calibration relates them. A window without artifact components is left
   unchanged.

The per-window cost is one eigendecomposition of a :math:`p \times p` matrix
and a few matrix products. The cutoff is high because the strongest direction
of a short window always looks stronger than the calibration's: below about
10, clean windows are changed too. The spectral weighting of the original
method is not applied, and the data should be high-pass filtered.

**When to use.** Short, large artifacts on many channels: movement, electrode
pops, muscle bursts. Requires a clean baseline (``mne-rt run`` records 60 s).

----

.. _denoising-maxwell:

RTMaxwellFilter — Real-Time SSS / tSSS
----------------------------------------

**Class:** :class:`mne_rt.tools.RTMaxwellFilter`

The Signal Space Separation (SSS) method :footcite:p:`taulu2004suppression` and its
temporal extension (tSSS) :footcite:p:`taulu2006spatiotemporal` exploit the physics of
quasi-static magnetic fields to separate brain-origin signals from external
interference in MEG recordings.

**Physical basis.** Inside the sensor array the magnetic field satisfies the
Laplace equation :math:`\nabla^2 \phi = 0`.  Solutions are decomposed into a
basis of *spherical harmonic multipoles*:

.. math::

   \phi(\mathbf{r}) =
   \sum_{\ell=1}^{L_{\mathrm{in}}} \sum_{m=-\ell}^{\ell}
   \alpha_{\ell m}\, \phi_{\ell m}^{\mathrm{in}}(\mathbf{r})
   \;+\;
   \sum_{\ell=1}^{L_{\mathrm{ex}}} \sum_{m=-\ell}^{\ell}
   \beta_{\ell m}\, \phi_{\ell m}^{\mathrm{ex}}(\mathbf{r})

where :math:`\phi^{\mathrm{in}}_{\ell m}` are the *internal* basis functions
(sources inside the array — brain signals) and
:math:`\phi^{\mathrm{ex}}_{\ell m}` are the *external* basis functions
(sources outside — environmental noise).

**SSS projector.** Let :math:`\mathbf{S}_{\mathrm{in}}` and
:math:`\mathbf{S}_{\mathrm{ex}}` be the basis matrices evaluated at all
sensor positions.  The SSS projector onto the internal subspace is:

.. math::

   \mathbf{P}_{\mathrm{SSS}} = \mathbf{S}_{\mathrm{in}}
   \mathbf{S}_{\mathrm{in}}^\dagger

where :math:`(\cdot)^\dagger` denotes the Moore–Penrose pseudoinverse.
Applied to raw MEG data :math:`\mathbf{X}`:

.. math::

   \hat{\mathbf{X}}_{\mathrm{SSS}} = \mathbf{P}_{\mathrm{SSS}}\, \mathbf{X}

This single matrix multiply (cached at calibration time) suppresses all signal
components that cannot originate inside the sensor array.

**tSSS — temporal extension.** Internal components that correlate with
external ones over a sliding time window indicate that interference has
"leaked" into the internal space (e.g., due to a nearby ferromagnetic object).
tSSS :footcite:p:`taulu2006spatiotemporal` removes these correlated components by projecting
the internal coefficients onto the subspace *orthogonal* to the external ones:

.. math::

   \hat{\boldsymbol{\alpha}} = \bigl(\mathbf{I}
   - \Pi_{\mathrm{corr}}\bigr)\, \boldsymbol{\alpha}

where :math:`\Pi_{\mathrm{corr}}` is the projector onto the directions of
:math:`\boldsymbol{\alpha}` that correlate above threshold with the external
coefficient matrix over the buffer.

**Real-time implementation in MNE-RT.**
:class:`~mne_rt.tools.RTMaxwellFilter` caches :math:`\mathbf{P}_{\mathrm{SSS}}`
once during ``fit()`` using :func:`mne.preprocessing.compute_maxwell_basis`,
then applies it as a matrix multiply per incoming chunk.  This gives:

- Zero additional latency beyond a matrix multiply per chunk.
- Numerical equivalence with offline MNE
  :func:`~mne.preprocessing.maxwell_filter` (verified to machine-epsilon
  level).

tSSS runs periodically on a rolling buffer with
:func:`~mne.preprocessing.maxwell_filter` (``st_only=True``, skipping the
already-applied spatial step).

**Empty-room noise covariance.** When an empty-room recording is provided,
:class:`~mne_rt.tools.RTMaxwellFilter` uses a system-identification approach:
MNE's full Maxwell filter (with noise-informed regularisation) is applied to a
Gaussian test signal, and the effective operator is recovered by least squares:

.. math::

   \mathbf{P}_{\mathrm{SSS}}^{\mathrm{ER}} =
   \mathbf{Y}\, \mathbf{X}^\dagger

where :math:`\mathbf{X}` is the test input (good-channel MEG) and
:math:`\mathbf{Y}` is the filtered output.  This transparently incorporates
fine calibration, cross-talk compensation, and noise-informed regularisation
into the single cached matrix — no re-implementation of SSS is required.

**Baseline requirement.** Unlike ASR or GEDAI, :class:`~mne_rt.tools.RTMaxwellFilter`
requires *no* baseline recording — :math:`\mathbf{P}_{\mathrm{SSS}}` depends
only on sensor geometry, which is fixed at scanner installation.

**When to use.** MEG data only.  Mandatory first denoising step in any MEG
pipeline.  Use SSS mode for environmental noise suppression; add tSSS when
nearby ferromagnetic objects or implants are present.

----

.. _denoising-bad-channel:

Bad Channel Detection
---------------------

**Class:** :class:`mne_rt.tools.BadChannelDetector`

Artifact correction assumes all channels are functional.  A disconnected or
noisy electrode contaminating adjacent channels can degrade every downstream
method.  :class:`~mne_rt.tools.BadChannelDetector` evaluates each incoming data
window against up to four independent criteria and uses a rolling-window
majority vote to flag persistently bad channels.

**Criteria**

``"flat"``
    Channels whose RMS amplitude falls below ``flat_threshold``.  Catches
    disconnected leads and dead electrodes.

``"variance"``
    Channels whose RMS is a *robust* outlier across all channels, measured
    by a MAD-based z-score:
    :math:`z = (\text{RMS} - \text{median})\;/\;(\text{MAD} \times 1.4826)`.
    Flags both excessively noisy and suspiciously quiet channels.

``"correlation"``
    Channels whose median absolute correlation with their :math:`K` nearest
    spatial neighbours falls below ``corr_threshold``.  Requires channel
    positions to be set in ``info`` (montage applied).  It assumes neighbours
    share signal, as on a scalp: simulated channels of independent noise all
    fail it, whatever their number. Simulate with a component the channels
    share, or leave it out (``method=["flat", "variance", "hf_noise"]``).

``"hf_noise"``
    Channels with an abnormally high ratio of HF power (> ``hf_cutoff`` Hz)
    to broadband power, using the same MAD z-score.  Catches EMG, loose
    cable noise, and intermittent contacts.

**Rolling-window vote.**  A channel is declared bad only when it is flagged
by at least one criterion in ≥ ``min_bad_frac`` of the last
``history_windows`` windows.  With the default ``min_bad_frac=0.5`` this
is a majority vote over the past 30 windows, suppressing false positives
from transient artifacts.

**Usage example**::

    detector = BadChannelDetector(raw.info, method="all")
    while streaming:
        window = stream.get_data(1.0)        # 1-second chunk
        bad_channels = detector.update(window)
        raw.info["bads"] = bad_channels

**In a session.**  :meth:`~mne_rt.RTStream.find_bad_channels` runs it over the
baseline and leaves the channels it finds out of the session; call it right
after :meth:`~mne_rt.RTStream.record_baseline`, before anything is fitted.
``record_main(track={"bad_channels": True})`` keeps it running on each window
and reports channels that go bad mid-session (:attr:`~mne_rt.RTStream.bad_channels_found`).

----

.. _denoising-riemannian-potato:

Riemannian Potato — Online Artifact Detection
---------------------------------------------

**Class:** :class:`mne_rt.tools.RiemannianPotatoDetector`

The *Riemannian Potato* :footcite:p:`barachant2014plug,barthelemy2019riemannian` is a
covariance-based method for **detecting** — rather than correcting —
artifactual data windows in real time.  It operates on the manifold of
symmetric positive-definite (SPD) matrices by computing the Riemannian
distance from each incoming covariance matrix to the geometric mean of a
clean calibration set.  When this distance exceeds a z-score threshold,
the window is flagged as an artifact and can be discarded or buffered for
later ICA clean-up.

**Why Riemannian geometry?**  Standard Euclidean distances on covariance
matrices are sensitive to the arbitrary scaling of individual channels.
The Riemannian (affine-invariant) metric is scale-invariant: multiplying
all channels by any positive constant leaves the distance unchanged.  This
makes the potato robust to amplitude drift and electrode-impedance changes
across sessions.

**Algorithm.**  Let :math:`\Sigma_t` be the sample covariance matrix of
window :math:`t` and :math:`\bar{\Sigma}` be the geometric mean of
calibration covariances.  The z-score is:

.. math::

    z_t = \frac{\delta(\Sigma_t, \bar{\Sigma}) - \mu_\delta}{\sigma_\delta}

where :math:`\delta` is the Riemannian distance and :math:`\mu_\delta`,
:math:`\sigma_\delta` are the mean and standard deviation of distances
computed over the calibration set.  Window :math:`t` is declared an
artifact when :math:`z_t > \theta` (default :math:`\theta = 3`).

.. note::

   The Riemannian Potato is a **detection** method, not a correction method.
   It identifies and rejects artifactual windows; it does not reconstruct
   clean signal from contaminated data.  Pair it with
   :class:`~mne_rt.tools.ORICA` or :class:`~mne_rt.tools.ASRDenoiser` when online
   *correction* is needed.

**Usage example**::

    from mne_rt.tools import RiemannianPotatoDetector

    # Calibrate on 60 clean 1-second windows
    detector = RiemannianPotatoDetector(threshold=3.0)
    detector.fit(clean_windows)       # shape (n_windows, n_ch, n_samples)

    while streaming:
        window = stream.get_data(1.0)
        is_clean, z_score = detector.detect(window)
        if is_clean:
            compute_nf_feature(window)
        else:
            logger.debug("Artifact detected (z=%.2f) — window skipped", z_score)

**In a session.**  ``record_main(track={"bad_windows": True})`` fits it on the
baseline and tests each window before artifact correction: a window outside the
potato gives no feedback, does not update the z-scoring, and is saved as
``n/a`` with a ``rejected`` column (:attr:`~mne_rt.RTStream.bad_window_rate`).

**When to use.**  Any EEG or MEG setup where transient artifacts (blinks,
muscle bursts, electrode pops) need to be excluded from the feature
computation.  Particularly effective when reliable reference channels for
LMS are unavailable.  Requires a short clean calibration phase (≥ 30 windows
recommended) before streaming begins.

----

.. _denoising-comparison:

Method comparison
-----------------

.. list-table::
   :header-rows: 1
   :widths: 18 12 14 14 14 14

   * - Method
     - Modality
     - Baseline needed
     - Reference ch.
     - Adapts online
     - Primary target
   * - LMS
     - EEG / MEG
     - No
     - Yes (EOG/ECG)
     - Yes
     - Ocular, cardiac
   * - ORICA
     - EEG / MEG
     - No
     - No
     - Yes
     - Mixed artifacts
   * - GEDAI
     - EEG / MEG
     - Yes (N s)
     - No
     - No
     - Cardiac, powerline
   * - ASR
     - EEG / MEG
     - Yes (N s)
     - No
     - No
     - Transient high-amplitude
   * - RTMaxwellFilter
     - MEG only
     - No
     - No
     - No (periodic tSSS)
     - Environmental noise
   * - BadChannelDetector
     - EEG / MEG
     - No
     - No
     - Yes (rolling)
     - Disconnected / noisy channels
   * - RiemannianPotatoDetector
     - EEG / MEG
     - Yes (N windows)
     - No
     - No (detection only)
     - Transient artifacts (blinks, muscle, pops)

----

See also the :ref:`artifact comparison example <sphx_glr_auto_examples_artifacts_ex_artifact_comparison.py>`
for a quantitative benchmark of LMS, ASR, and GEDAI on simulated EEG, and the
:ref:`RTMaxwell example <sphx_glr_auto_examples_artifacts_ex_maxwell_realtime.py>`
for a demonstration of real-time SSS on the MNE sample MEG dataset.

----

References
----------

.. footbibliography::
