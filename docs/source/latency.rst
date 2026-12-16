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
on LSL would.

.. code-block:: bash

    python benchmarks/latency.py --channels 32 64 128 --chunk-size 1 10 --duration 30

Results
-------

Apple M-series laptop, macOS 26, Python 3.11, mne-lsl 1.15, 512 Hz,
``sensor_power`` on 1 s windows, 30 s per row. Milliseconds, median and 95th
percentile.

.. list-table::
   :header-rows: 1

   * - Channels
     - Chunk (samples)
     - Sample to read
     - Sample to output
     - Output to received
     - Sample to received
   * - 32
     - 1
     - 1.7 / 2.6
     - 2.3 / 3.3
     - 0.3 / 0.3
     - 2.5 / 3.6
   * - 32
     - 10
     - 9.9 / 18.6
     - 10.5 / 19.2
     - 0.3 / 0.4
     - 10.8 / 19.5
   * - 64
     - 1
     - 1.8 / 2.8
     - 2.5 / 3.5
     - 0.3 / 0.3
     - 2.7 / 3.8
   * - 64
     - 10
     - 9.7 / 18.9
     - 10.5 / 19.6
     - 0.3 / 0.4
     - 10.8 / 20.0
   * - 128
     - 1
     - 1.6 / 2.5
     - 2.7 / 3.5
     - 0.3 / 0.4
     - 2.9 / 3.8
   * - 128
     - 10
     - 10.2 / 18.8
     - 11.1 / 19.7
     - 0.3 / 0.4
     - 11.4 / 20.1

Reading them
------------

- **The amplifier's chunk size sets most of it.** A sample waits in its chunk
  until the chunk is pushed: up to one chunk (19.5 ms for 10 samples at 512 Hz).
  Most devices let you choose a smaller chunk.
- **Computing and sending take about 1 ms** for band power, growing with the
  channel count. Heavier modalities (source space, connectivity) cost more; their
  per-window time is in the delays file.
- **LSL transport on one machine takes about 0.3 ms.** Across a network, add its
  latency.
- **This is not the latency to the participant.** A display adds its refresh
  (up to 17 ms at 60 Hz), and a stimulator its own delay. The window's length is
  a delay of another kind: a feature on a 1 s window describes the last second,
  centred 0.5 s in the past.

Results depend on the machine and its load: report them with the machine.
