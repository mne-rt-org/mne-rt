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

Modalities
----------

Your own neurofeedback feature, run by :meth:`~mne_rt.RTStream.record_main`
beside the built-in modalities (see :ref:`custom-modalities`).

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.Modality
   mne_rt.SessionContext
   mne_rt.register_modality

The built-in modalities, as classes: give one to ``modality=`` to run it with
parameters of your own (see :ref:`modalities` for each one's formula).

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

   mne_rt.tools.AdaptiveLMSFilter
   mne_rt.tools.ORICA
   mne_rt.tools.GEDAIDenoiser
   mne_rt.tools.AdaptiveMultibandGEDAIDenoiser
   mne_rt.tools.ASRDenoiser
   mne_rt.tools.RTMaxwellFilter

Quality control
---------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.tools.BadChannelDetector
   mne_rt.tools.RiemannianPotatoDetector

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

   mne_rt.OSCSender
   mne_rt.LSLSender
   mne_rt.SessionMonitor

Tools & utilities
-----------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.tools.simulate_raw
   mne_rt.tools.simulate_nf_session
   mne_rt.modalities.ModalityMixin

BIDS I/O
--------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.tools.save_as_bids

Logging
-------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   mne_rt.set_log_level
