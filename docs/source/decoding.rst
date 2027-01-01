.. _decoding:

Decoding
========

A decoder learns, from labelled calibration trials, to tell conditions apart
in a window of data, such as imagining the left hand or the right. In a
session it gives each window a probability, which is fed back like any other
feature: smoothed, judged, sent and saved. This page explains what
the decoder computes and how it fits into a session; the tutorials show it at
work, from :ref:`fitting and validating a decoder <tut-decoding-fit>` to
:ref:`running it in a session <tut-decoding-live>`.

.. code-block:: text

   calibration trials -> RTDecode.fit(X, y) -> RTStream.set_decoder()
   each window -> RTDecode.predict_proba() -> the "decode" modality's value

.. contents:: Contents
   :local:
   :depth: 1

----

.. _decoding-decoder:

The decoder
-----------

**Class:** :class:`mne_rt.RTDecode`

A decoder is a scikit-learn pipeline of two steps, built from MNE's
:mod:`mne.decoding`: a spatial filter that turns a window
:math:`\mathbf{X} \in \mathbb{R}^{p \times n}` (channels by samples) into a
few features, and a classifier that turns the features into a probability per
class.

**Common spatial patterns** (``spatial_filter="csp"``, the default,
:class:`mne.decoding.CSP`) :footcite:p:`ramoser2000optimal,blankertz2008optimizing`.
With :math:`\mathbf{C}_1` and :math:`\mathbf{C}_2` the two classes' mean
covariance matrices, each filter :math:`\mathbf{w}` maximises the variance of
one class relative to both:

.. math::

   \mathbf{w}^\star = \arg\max_{\mathbf{w}}
       \frac{\mathbf{w}^\top \mathbf{C}_1 \mathbf{w}}
            {\mathbf{w}^\top (\mathbf{C}_1 + \mathbf{C}_2)\, \mathbf{w}}

which is the generalised eigenproblem
:math:`\mathbf{C}_1 \mathbf{w} = \lambda (\mathbf{C}_1 + \mathbf{C}_2) \mathbf{w}`.
The covariances are shrunk (Ledoit-Wolf), so a short calibration still gives
stable filters, and the ``n_components`` filters that tell the classes apart
best are kept (MNE's mutual-information order). Each window's features are the
log of their mean power:

.. math::

   f_k = \log \frac{1}{n} \left\lVert \mathbf{w}_k^\top \mathbf{X} \right\rVert^2

Imagined movement weakens the mu and beta rhythms over the opposite motor
cortex, so the classes differ in band power at a few sites: what CSP finds.
A band-pass on the stream (``bandpass_freq`` on :class:`~mne_rt.RTStream`)
keeps the rhythms CSP is looking for; calibration and session are filtered
alike.

**Scaler** (``spatial_filter="scaler"``): :class:`mne.decoding.Scaler`
standardises each channel (its mean and standard deviation over the
calibration's samples), and :class:`mne.decoding.Vectorizer` keeps
every sample as a feature. It makes no assumption about power, so it suits
classes that differ in the time course itself, such as evoked responses.

**The classifier** is ``estimator=``, a logistic regression by default. For
two classes it gives the second, ``classes_[1]``, the probability

.. math::

   P(y = \texttt{classes\_[1]} \mid \mathbf{f}) = \sigma\!\left(\boldsymbol{\beta}^\top \mathbf{f} + b\right),
   \qquad \sigma(z) = \frac{1}{1 + e^{-z}}

and the first the rest; with more classes, a softmax over one score per class.

Any scikit-learn classifier with ``predict_proba`` can take its place, such as
linear discriminant analysis (``LinearDiscriminantAnalysis()``) or
``SVC(probability=True)``.

----

.. _decoding-calibration:

Calibrating
-----------

The decoder is fitted on labelled trials before the session and then stays
fixed: each window costs one pass through the fitted pipeline.

**In the session.** With a marker stream sending the cues,
:meth:`~mne_rt.RTStream.record_calibration` records a labelled run, keeping the
windows during which one condition runs throughout (from ``discard`` seconds
after its cue), filtered as the session's windows will be.
:meth:`~mne_rt.RTStream.fit_decoder` fits and cross-validates a decoder on
them and attaches it, and :func:`mne_rt.viz.check_decoder` shows the result
before feedback starts:

.. code-block:: python

    from mne_rt.viz import check_decoder

    nf.connect_marker_stream("cues", marker_id={"left": 1, "right": 2})
    choice = "again"
    while choice == "again":
        nf.record_calibration(120, winsize=1.0)
        nf.fit_decoder()
        choice = check_decoder(nf)  # Start feedback, Calibrate again or Cancel
    if choice == "feedback":
        nf.record_main(duration=300, modality="decode", winsize=1.0)

On a replayed recording, :meth:`~mne_rt.RTStream.connect_mock_markers` takes
its annotations as the cues. On the :doc:`command line <cli>`,
``mne-rt run --subject sub01 --subjects-dir /data --duration 300 --winsize 1
--modality decode --marker-stream cues --marker-id left=1 right=2 --calibrate 120``
does the same.

**Offline.** From a prior session or a calibration block, ``X`` holds the
trials ``(n_epochs, n_channels, n_times)`` and ``y`` one label each; string
labels such as ``"left"`` and ``"right"`` give readable ``classes_``:

.. code-block:: python

    decoder = mne_rt.RTDecode(info=epochs.info, spatial_filter="csp", n_components=4)
    decoder.fit(X, y)
    nf.set_decoder(decoder)

.. important::

   The session's windows must be what the decoder was fitted on: the same
   length (``winsize``), the same filter, and the same channels in the same
   order. A different number of channels is refused before the session; the
   same channels in another order are not detected, and degrade every
   prediction.

----

.. _decoding-feedback:

The probability fed back
------------------------

**Class:** :class:`mne_rt.modalities.Decode`

The ``"decode"`` modality's value is the probability the decoder gives one
class, ``decoder.classes_[class_index]`` (the second by default):

.. code-block:: python

    nf.record_main(duration=300, modality="decode", modality_params={"decode": {"class_index": 0}})

It is a probability and not a label because it then passes through the same
steps as every modality's value: smoothing (and z-scoring, with
``normalize=True``) mean something for a number between 0 and 1, not for a
class name. A protocol judges the smoothed value: with ``normalize=False``, a
threshold of 0.6 rewards the windows where the smoothed probability of
``classes_[class_index]`` passes 60 %; with ``normalize=True`` the threshold is
in z-scores.

The value is always that one class's probability, whichever hand is cued. To
reward the cued hand, give the modality one protocol per condition, as the
marker stream labels the windows:

.. code-block:: python

    from mne_rt.protocols import ThresholdProtocol

    protocol = {
        "decode": {
            "right": ThresholdProtocol(0.6, direction="up"),  # P(right) high
            "left": ThresholdProtocol(0.4, direction="down"),  # P(right) low
        }
    }
    nf.record_main(duration=300, modality="decode", protocol=protocol)

:meth:`~mne_rt.RTDecode.predict` gives the label, outside a session.

----

.. _decoding-validation:

Validating
----------

``decoder.pipeline`` is a scikit-learn ``Pipeline``, so its model-selection
tools work on it. Cross-validate before a session:
:meth:`~mne_rt.RTStream.fit_decoder` does (``cv=5``), keeping the windows of
one cue's block in the same fold, so that neighbouring windows do not inflate
the score. Offline:

.. code-block:: python

    from sklearn.model_selection import StratifiedKFold, cross_val_score

    scores = cross_val_score(decoder.pipeline, X, y, cv=StratifiedKFold(5))

For CSP, the patterns show what it learned, as in MNE's decoding tutorials:

.. code-block:: python

    csp = decoder.pipeline.named_steps["csp"]
    csp.plot_patterns(epochs.info, components=range(csp.n_components))

:ref:`tut-decoding-fit` checks accuracy, patterns, and how many trials and how
long a window a decoder needs; MNE's `decoding across time
<https://mne.tools/stable/auto_examples/decoding/decoding_time_generalization_conditions.html>`_
helps choose when in the trial to place the window.

----

.. _decoding-next:

On the roadmap
--------------

The decoder stays fixed during a session today. The :doc:`roadmap <roadmap>`
has the next steps: decoders that keep learning during a session, and
pretrained EEG models (foundation models): an encoder kept frozen, with a small
head fitted on the calibration run, through maintained packages rather than
reimplemented.

----

See also
--------

* :ref:`sphx_glr_auto_examples_decoding_ex_motor_imagery_decode.py`: a motor
  imagery decoder on PhysioNet data, cross-validated and run on a replayed
  stream.
* :class:`~mne_rt.combiners.LearnedCombiner`: a fitted model over several
  modalities' values, rather than over raw windows.
* :doc:`cli`: ``mne-rt demo-decode`` runs the whole workflow.

References
----------

.. footbibliography::
