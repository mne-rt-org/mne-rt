.. _modalities:

Modalities
==========

.. currentmodule:: mne_rt

A modality turns each analysis window into one value to feed back. Select a
built-in one by its name, with ``modality=`` in
:meth:`~mne_rt.RTStream.record_main` or ``--modality`` in the
:doc:`command line <../cli>`, and change its defaults with ``modality_params``,
e.g. ``modality_params={"sensor_power": {"frange": [4, 8]}}``; or give an
instance, ``modality=mne_rt.modalities.SensorPower(frange=(4, 8))``. Each class's page has the
formula, the parameters with their defaults, and the references. The
:ref:`real-time features tutorials <sphx_glr_auto_tutorials_features>` show
them running.

.. autosummary::
   :toctree: ../generated/
   :nosignatures:

   modalities.SensorPower
   modalities.BandRatio
   modalities.ErdErs
   modalities.Laterality
   modalities.LateralityErdErs
   modalities.IndividualPeakPower
   modalities.Hjorth
   modalities.SpectralCentroid
   modalities.ArgmaxFreq
   modalities.PeakAlphaFreq
   modalities.Scp
   modalities.Entropy
   modalities.InstantaneousPhase
   modalities.Microstates
   modalities.SensorConnectivity
   modalities.ConnectivityRatio
   modalities.CfcSensor
   modalities.SensorGraph
   modalities.SourcePower
   modalities.SourceConnectivity
   modalities.SourceGraph
   modalities.Decode

.. _custom-modalities:

Your own modality
-----------------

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
   :toctree: ../generated/
   :nosignatures:

   Modality
   SessionContext
   register_modality
