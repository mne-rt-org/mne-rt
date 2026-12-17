.. _latency:

Latency
=========

How long it takes from a sample leaving the amplifier to the feedback computed
on it leaving MNE-RT. Every session measures this with
``record_main(estimate_delays=True)``: :attr:`~mne_rt.RTStream.latencies` holds,
per window, how old its newest sample was when the window was read and when its
outputs had been sent. The session's delays file and report summarise them. They
need the samples' timestamps on this machine's clock, so a live stream is
measured only when connected with clocksync (``processing_flags="all"``).

The benchmark
-------------

``benchmarks/latency.py`` in the repository measures the whole loop. An LSL
outlet plays the part of an amplifier, pushing simulated EEG in chunks, each
stamped as it is pushed, from its own process as a driver would. A session,
connected with clocksync, computes band power on 1 s windows and sends
it on an LSL outlet, and a separate inlet receives it, as a stimulator listening
on LSL would. It then times each feature method on its own.

.. code-block:: bash

    python benchmarks/latency.py --channels 32 64 128 --chunk-size 1 4 10 --source --plot figures/

Results
-------

Apple M-series laptop, macOS 26, Python 3.11, mne-lsl 1.15, 512 Hz,
``sensor_power`` on 1 s windows, 30 s per setting.

.. image:: _static/latency/latency_loop.png
   :class: only-light
   :alt: Cumulative distributions of the time from a sample to its output being received, for 1, 4 and 10 samples per chunk, at 32, 64 and 128 channels

.. image:: _static/latency/latency_loop_dark.png
   :class: only-dark
   :alt: Cumulative distributions of the time from a sample to its output being received, for 1, 4 and 10 samples per chunk, at 32, 64 and 128 channels

For each window, the time from a sample to its output being received: each
curve gives the fraction of windows (y) that took at most that long (x).

Sample to received, in milliseconds, median and 95th percentile:

.. list-table::
   :header-rows: 1

   * - Channels
     - 1 sample per chunk
     - 4 samples per chunk
     - 10 samples per chunk
   * - 32
     - 2.5 / 3.4
     - 5.3 / 8.8
     - 12.1 / 19.8
   * - 64
     - 2.6 / 3.6
     - 4.8 / 8.5
     - 11.1 / 19.9
   * - 128
     - 3.2 / 4.4
     - 5.4 / 9.2
     - 12.2 / 20.8

Of these, the LSL transport from output to inlet took 0.3 ms, and computing
and sending 0.6 to 1.2 ms; the rest is the sample's wait in its chunk.

Each method's compute time
--------------------------

Each method timed alone on a simulated 64-channel recording at 256 Hz, 1 s
windows: every sensor-space method that needs no extra input, and the
source-space ones on ``fsaverage`` (``--source``), ``source_power`` with each
inverse method.

.. image:: _static/latency/latency_methods.png
   :class: only-light
   :alt: Compute time per window of 23 feature methods, from 0.4 ms for source_power to 99 ms for cfc_sensor

.. image:: _static/latency/latency_methods_dark.png
   :class: only-dark
   :alt: Compute time per window of 23 feature methods, from 0.4 ms for source_power to 99 ms for cfc_sensor

Source space costs little per window because its inverse is computed once,
before the first window: the forward model, the noise covariance from the
baseline and the inverse operator took 4.6 to 6.3 s here (eLORETA the longest).
Each window is then a product with the rows of the inverse for its regions.

Reading them
------------

- **The amplifier's chunk size sets most of the loop's latency.** A sample waits
  in its chunk until the chunk is pushed: up to one chunk (19.5 ms for 10 samples
  at 512 Hz). Most devices let you choose a smaller chunk.
- **Most methods take under 7 ms per window**, source power under 1 ms.
  Connectivity and graph measures take 10 to 45 ms, and phase-amplitude coupling
  (``cfc_sensor``) about 100 ms: all well within the half-window step (500 ms
  here), but added to the latency of each output. Several modalities in one
  session run in parallel.
- **LSL transport on one machine takes about 0.3 ms.** Across a network, add its
  latency.
- **This is not the latency to the participant.** A display adds its refresh
  (up to 17 ms at 60 Hz), and a stimulator its own delay. The window's length is
  a delay of another kind: a feature on a 1 s window describes the last second,
  centred 0.5 s in the past.

Results depend on the machine and its load: report them with the machine.
:ref:`tut-measure-latency` measures a session of your own. To
redraw the figures from saved results, run
``python benchmarks/latency.py --json results.json --plot figures/``, then
``--from-json results.json --plot figures/``.
