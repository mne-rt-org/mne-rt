.. _api-combiners:

Feature combiners
=================

.. currentmodule:: mne_rt.combiners

Reduce multiple parallel NF feature values to a single mixed feedback score.
See :class:`~mne_rt.combiners.FeatureCombiner` for the base-class interface.

.. autosummary::
   :toctree: ../generated/
   :nosignatures:

   FeatureCombiner
   WeightedSumCombiner
   GeometricMeanCombiner
   ZScoredNormCombiner
   LearnedCombiner
