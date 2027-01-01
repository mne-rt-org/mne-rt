.. _api:

API Reference
=============

This page provides the complete API reference for **MNE-RT**.

Core
----

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.RTStream
   mne_rt.RTEpochs
   mne_rt.ArrayStream
   mne_rt.MarkerArrayStream

Decoding
--------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.RTDecode

.. _modalities:

Modalities
----------

A modality turns each analysis window into one value to feed back. Select a
built-in one by its name, with ``modality=`` in
:meth:`~mne_rt.RTStream.record_main` or ``--modality`` in the
:doc:`command line <cli>`, and change its defaults with ``modality_params``,
e.g. ``modality_params={"sensor_power": {"frange": [4, 8]}}``; or give an
instance, ``modality=mne_rt.modalities.SensorPower(frange=(4, 8))``. Each class's page has the
formula, the parameters with their defaults, and the references. The
:ref:`real-time features tutorials <sphx_glr_auto_tutorials_features>` show
them running.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.modalities.SensorPower
   mne_rt.modalities.BandRatio
   mne_rt.modalities.ErdErs
   mne_rt.modalities.Laterality
   mne_rt.modalities.LateralityErdErs
   mne_rt.modalities.IndividualPeakPower
   mne_rt.modalities.Hjorth
   mne_rt.modalities.SpectralCentroid
   mne_rt.modalities.ArgmaxFreq
   mne_rt.modalities.PeakAlphaFreq
   mne_rt.modalities.Scp
   mne_rt.modalities.Entropy
   mne_rt.modalities.InstantaneousPhase
   mne_rt.modalities.Microstates
   mne_rt.modalities.SensorConnectivity
   mne_rt.modalities.ConnectivityRatio
   mne_rt.modalities.CfcSensor
   mne_rt.modalities.SensorGraph
   mne_rt.modalities.SourcePower
   mne_rt.modalities.SourceConnectivity
   mne_rt.modalities.SourceGraph
   mne_rt.modalities.Decode

.. _custom-modalities:

A feature that is not among these is a :class:`~mne_rt.Modality` subclass: a
``name``, its parameters in ``__init__`` (each with a default), a
:meth:`~mne_rt.Modality.prepare` run once before the session with a
:class:`~mne_rt.SessionContext`, and a call that turns one window,
``(n_channels, n_times)``, into one value. Give an instance to ``modality=``,
alone or beside built-in names; its values are smoothed, z-scored, judged,
sent, shown and saved under its name. Register the class with
:func:`~mne_rt.register_modality` to select it by name, with
``modality_params`` and instance labels. The
:ref:`sphx_glr_auto_examples_features_ex_custom_modality.py` example writes
one.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.Modality
   mne_rt.SessionContext
   mne_rt.register_modality

Source space
------------

Regions of interest and cached source-space operators.  A volume source space
combined with the ``aparc+aseg`` atlas gives access to subcortical structures,
which do not exist on the cortical surface.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.SourceModel
   mne_rt.ROI
   mne_rt.resolve_rois
   mne_rt.list_rois

Visualisation
-------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.viz.NFPlot
   mne_rt.viz.RawPlot
   mne_rt.viz.EpochPlot
   mne_rt.viz.BrainPlot
   mne_rt.viz.EvokedBrainPlot
   mne_rt.viz.TopomapPlot
   mne_rt.viz.PSDPlot
   mne_rt.viz.SpectrogramPlot
   mne_rt.viz.OperatorPanel
   mne_rt.viz.SessionMonitor
   mne_rt.viz.SessionReplay
   mne_rt.viz.RunComparison
   mne_rt.viz.ConnectivityPlot
   mne_rt.viz.TopoPlot
   mne_rt.viz.ButterflyPlot
   mne_rt.viz.TFRPlot
   mne_rt.viz.CompareEvoked
   mne_rt.viz.check_decoder
   mne_rt.viz.forget_window_positions

Artifact correction
-------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.preprocessing.AdaptiveLMSFilter
   mne_rt.preprocessing.ORICA
   mne_rt.preprocessing.GEDAIDenoiser
   mne_rt.preprocessing.AdaptiveMultibandGEDAIDenoiser
   mne_rt.preprocessing.ASRDenoiser
   mne_rt.preprocessing.RTMaxwellFilter

Quality control
---------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.preprocessing.BadChannelDetector
   mne_rt.preprocessing.RiemannianPotatoDetector

NF Protocols
------------

See :doc:`protocols` for the full protocol guide with formulas and examples.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.protocols.ThresholdProtocol
   mne_rt.protocols.ZScoreProtocol
   mne_rt.protocols.PercentileProtocol
   mne_rt.protocols.LinearTrendProtocol
   mne_rt.protocols.ShamProtocol
   mne_rt.protocols.UpDownStaircaseProtocol
   mne_rt.protocols.MultiBandProtocol
   mne_rt.protocols.RLProtocol
   mne_rt.protocols.OperantProtocol
   mne_rt.protocols.TransferProtocol

Feature combiners
-----------------

Reduce multiple parallel NF feature values to a single mixed feedback score.
See :class:`~mne_rt.combiners.FeatureCombiner` for the base-class interface.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.combiners.FeatureCombiner
   mne_rt.combiners.WeightedSumCombiner
   mne_rt.combiners.GeometricMeanCombiner
   mne_rt.combiners.ZScoredNormCombiner
   mne_rt.combiners.LearnedCombiner

Feedback output
---------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.FeedbackSender
   mne_rt.OSCSender
   mne_rt.LSLSender

Simulation
----------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.simulation.simulate_label_rhythm
   mne_rt.simulation.simulate_nf_session

Tools & utilities
-----------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.modalities.ModalityMixin

File I/O
--------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.io.save_as_bids

Logging
-------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.set_log_level
