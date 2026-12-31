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
on LSL would. It then times each feature method and each artifact correction
on its own, and each live viewer's frame on the screen it runs on.

.. code-block:: bash

    python benchmarks/latency.py --channels 32 64 128 --chunk-size 1 4 10 --viewers 32 64 128 --source --plot figures/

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
     - 2.5 / 3.7
     - 5.7 / 9.3
     - 12.0 / 20.3
   * - 64
     - 2.9 / 3.6
     - 5.4 / 9.2
     - 12.1 / 21.0
   * - 128
     - 2.9 / 4.1
     - 6.1 / 10.1
     - 12.0 / 20.5

Of these, the LSL transport from output to inlet took 0.3 to 0.4 ms, and
computing and sending 0.6 to 1.2 ms; the rest is the sample's wait in its chunk.

Each method's compute time
--------------------------

Each method timed alone on a simulated 64-channel recording at 256 Hz, 1 s
windows: every sensor-space method that needs no extra input, the source-space
ones on ``fsaverage`` (``--source``), ``source_power`` with each inverse method,
and each artifact correction, fitted on the baseline as a session does.

.. image:: _static/latency/latency_methods.png
   :class: only-light
   :alt: Compute time per window of 23 feature methods and 5 artifact corrections, from 0.2 ms for GEDAI to 211 ms for multiband GEDAI

.. image:: _static/latency/latency_methods_dark.png
   :class: only-dark
   :alt: Compute time per window of 23 feature methods and 5 artifact corrections, from 0.2 ms for GEDAI to 211 ms for multiband GEDAI

Source space costs little per window because its inverse is computed once,
before the first window: the forward model, the noise covariance from the
baseline and the inverse operator took 4.5 to 6.4 s here (eLORETA the longest).
Each window is then a product with the rows of the inverse for its regions.

An artifact correction runs before the features, so its time adds to every
output's. Multiband GEDAI (``fit_gedai(multiband="causal")``) cleans each 50 ms
of data as it arrives, eight bands with a filter fitted for each, about 200 ms
per window here; its filters also delay what it outputs, by about 1 s at
256 Hz with the default ``causal_prefilter_mode="none"`` (or 17.5 s with
``"reference"``).

The viewers
-----------

Each viewer's frame on this machine's screen (HiDPI): new data in, then painted,
as a session's timers run them. All viewers share one thread, so a long frame
delays the others' too; at 30 frames a second, a frame has 33 ms.

.. list-table:: Frame, in milliseconds, median / 95th percentile
   :header-rows: 1

   * - Viewer (refreshed)
     - 32 channels
     - 64 channels
     - 128 channels
   * - NFPlot (30 Hz)
     - 12.6 / 20.7
     - 11.4 / 18.4
     - 14.3 / 27.4
   * - RawPlot, 20 channels a page (30 Hz)
     - 8.6 / 11.1
     - 8.3 / 10.2
     - 8.1 / 10.1
   * - PSDPlot (each window)
     - 7.4 / 8.5
     - 15.5 / 16.2
     - 10.0 / 10.6
   * - SpectrogramPlot (each window)
     - 3.7 / 4.1
     - 3.7 / 4.2
     - 3.8 / 4.3
   * - TopomapPlot (each window)
     - 22.4 / 23.2
     - 22.8 / 23.9
     - 23.6 / 25.5

Where the viewers cannot keep up, they refresh less often rather than delay the
session: its loop runs in its own thread, and the windows stay responsive.
RawPlot and PSDPlot report their own frame time (``frame_ms``) and say in the
log when it is longer than the time between frames.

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
- **Artifact correction adds 0.2 to 8 ms**, multiband GEDAI about 200 ms.
- **LSL transport on one machine takes about 0.3 ms.** Across a network, add its
  latency.
- **The viewers take 4 to 15 ms a frame**, TopomapPlot about 23 ms. They draw on
  the Qt thread, not the session's, so they do not delay the feedback sent on
  OSC or LSL.
- **This is not the latency to the participant.** A display adds its refresh
  (up to 17 ms at 60 Hz), and a stimulator its own delay. The window's length is
  a delay of another kind: a feature on a 1 s window describes the last second,
  centred 0.5 s in the past.

Results depend on the machine and its load: report them with the machine.
:ref:`tut-measure-latency` measures a session of your own. To
redraw the figures from saved results, run
``python benchmarks/latency.py --json results.json --plot figures/``, then
``--from-json results.json --plot figures/``.
