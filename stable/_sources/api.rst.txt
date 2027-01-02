.. _api:

API Reference
=============

MNE-RT's public API, one page per part of a session, as in MNE-Python.

.. toctree::
   :maxdepth: 2

   api/core
   api/modalities
   api/source
   api/decoding
   api/preprocessing
   api/protocols
   api/combiners
   api/feedback
   api/viz
   api/simulation
   api/io
   api/logging

.. raw:: html

   <script>
   // This page's sections before 1.4, now pages of their own.
   (function () {
     var moved = {"#core": "api/core.html", "#decoding": "api/decoding.html", "#modalities": "api/modalities.html", "#custom-modalities": "api/modalities.html#custom-modalities", "#source-space": "api/source.html", "#visualisation": "api/viz.html", "#artifact-correction": "api/preprocessing.html#artifact-correction", "#quality-control": "api/preprocessing.html#quality-control", "#nf-protocols": "api/protocols.html", "#feature-combiners": "api/combiners.html", "#feedback-output": "api/feedback.html", "#simulation": "api/simulation.html", "#file-i-o": "api/io.html", "#logging": "api/logging.html"};
     if (moved[location.hash]) location.replace(moved[location.hash]);
   })();
   </script>
