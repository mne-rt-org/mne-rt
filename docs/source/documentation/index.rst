.. _documentation:

Documentation
=============

.. note::

   New to MNE-RT? :doc:`Install </install>` it, then follow :doc:`/get_started`: a
   first session on a recording played back as if from an amplifier.

MNE-RT's documentation has four main parts:

1. :doc:`Tutorials </auto_tutorials/index>` explain, step by step and with the
   output each step gives, how a session works: from a stream to feedback,
   the features, the protocols, artifact correction and decoding.
2. :doc:`Examples </auto_examples/index>` are shorter, complete scripts for
   one task each: a neurofeedback paradigm, a study design, a comparison.
3. The guides below explain one part of MNE-RT in depth, with the formulas
   and the references.
4. The :doc:`API reference </api>` documents every class and function, each
   with the examples that use it.

Every tutorial and example runs without an amplifier, on simulated data or a
recording played back as a stream.

Guides
------

- :doc:`session`: what happens before, during and after a session, window by
  window.
- :doc:`/visualization`: the live viewers, what each shows and when to use it.
- :doc:`/protocols`: how each window is judged a success, with the formulas.
- :doc:`/denoising`: the artifact correction methods, with the formulas.
- :doc:`/decoding`: what a decoder computes, and how it fits into a session.
- :doc:`/latency`: how long each step takes, measured.
- :doc:`/cli`: the ``mne-rt`` command.
- :doc:`glossary`: the words this documentation uses.

The project
-----------

- :doc:`design`: the rules MNE-RT is built by.
- :doc:`citing`: how to cite MNE-RT.
- :doc:`/whats_new`: the changes in each version.
- :doc:`/roadmap`: what is built, and the larger goals ahead.

.. toctree::
   :hidden:
   :caption: Learning

   /get_started
   /auto_tutorials/index
   /auto_examples/index

.. toctree::
   :hidden:
   :caption: Guides

   session
   /visualization
   /protocols
   /denoising
   /decoding
   /latency
   /cli
   glossary

.. toctree::
   :hidden:
   :caption: The project

   design
   citing
   /roadmap
