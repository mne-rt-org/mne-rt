.. _api-preprocessing:

Preprocessing
=============

.. currentmodule:: mne_rt.preprocessing

Artifact correction and bad-channel detection, as MNE's :mod:`mne.preprocessing`;
see :doc:`../denoising`.

Artifact correction
-------------------

.. autosummary::
   :toctree: ../generated/
   :nosignatures:

   AdaptiveLMSFilter
   ORICA
   GEDAIDenoiser
   AdaptiveMultibandGEDAIDenoiser
   ASRDenoiser
   RTMaxwellFilter

Quality control
---------------

.. autosummary::
   :toctree: ../generated/
   :nosignatures:

   BadChannelDetector
   RiemannianPotatoDetector
