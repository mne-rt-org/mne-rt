"""The acquisition thread of :meth:`~mne_rt.RTStream.record_main`.

Each hop it reads a window, cleans it, computes the features, judges them,
sends the feedback, and appends the results to the run's
:class:`~mne_rt._session._Session`. The viewers read from the queues it fills.
"""

from __future__ import annotations

import queue as _queue
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from mne_rt._logging import logger
from mne_rt._session import _Session
from mne_rt.combiners import ZScoredNormCombiner
from mne_rt.modalities import EdgeValues
from mne_rt.protocols._utils import _protocol_for, evaluate_protocol, judged_threshold


def _edge_snapshot(value: EdgeValues, t: float) -> dict:
    """A connectivity value's pairs, as plain data for the viewer's thread."""
    return {
        "time": float(t),
        "value": float(value),
        "edges": value.edges.copy(),
        "labels": value.labels,
        "metric": value.metric,
        "signed": value.signed,
        "space": value.space,
        "nodes": value.nodes,
        "sides": value.sides,
    }


def _combiner_parts(combiner, values: dict, mods: list) -> Optional[list]:
    """``combiner.contributions(values)`` as one part per modality, in order,
    or ``None``: what NFPlot draws under the combined trace. A part no
    modality has (an intercept) is left to NFPlot, as the trace's remainder."""
    contributions = getattr(combiner, "contributions", None)
    if contributions is None:  # a combiner not derived from FeatureCombiner
        return None
    try:
        parts = contributions(values)
        if parts is None:
            return None
        return [float(parts.get(m, 0.0)) for m in mods]
    except Exception:  # user code: the feedback must go on without the parts
        logger.debug("%s.contributions() failed.", type(combiner).__name__, exc_info=True)
        return None


@dataclass(eq=False)
class _AcquisitionLoop:
    """The loop record_main runs on its own thread, and everything it reads.

    ``rt`` is the session's :class:`~mne_rt.RTStream` and ``sess`` the state it
    writes. The other fields are the run's settings and the helpers record_main
    builds for it (correction, z-scoring, the viewers' pushes), set once before
    the thread starts. ``has_nf_plot`` and ``has_op_panel`` are cleared when the
    viewers close, so the loop holds no window.
    """

    rt: Any
    sess: _Session
    has_nf_plot: bool
    has_op_panel: bool
    apply_zscore: Any
    artifact_limits: Any
    causal_gedai: Any
    channel_detector: Any
    correct: Any
    display_mods: Any
    feed_raw: Any
    good_rows: Any
    marker_labels: Any
    marker_reader: Any
    marker_start_condition: Any
    marker_stream: Any
    now: Any
    pick_rows: Any
    picks_all: Any
    poll_markers: Any
    potato: Any
    proto_map: Any
    push_brain: Any
    push_psd: Any
    push_spec: Any
    push_topo: Any
    snr_frange: Any
    stamp_lead: Any
    track_latency: Any
    trial_mods: Any
    brain_queue: Any
    combined_name: Any
    combiner: Any
    conn_queue: Any
    duration: Any
    estimate_delays: Any
    gate_conditions: Any
    hist_queue: Any
    mods: Any
    monitors: Any
    modalities: Any
    nf_queue: Any
    psd_queue: Any
    raw_queue: Any
    senders: Any
    signal_smoothing: Any
    spec_queue: Any
    specs: Any
    topo_queue: Any
    track_artifact_rate: Any
    track_snr: Any
    winsize: Any
    zscore_normalize: Any
    zscore_warmup: Any

    def run(self) -> None:
        """Run until the duration has passed or ``sess.stop`` is set."""
        rt = self.rt
        sess = self.sess
        _apply_zscore = self.apply_zscore
        _artifact_limits = self.artifact_limits
        _causal_gedai = self.causal_gedai
        _channel_detector = self.channel_detector
        _correct = self.correct
        _display_mods = self.display_mods
        _feed_raw = self.feed_raw
        _good_rows = self.good_rows
        _marker_labels = self.marker_labels
        _marker_reader = self.marker_reader
        _marker_start_condition = self.marker_start_condition
        _marker_stream = self.marker_stream
        _now = self.now
        _pick_rows = self.pick_rows
        _picks_all = self.picks_all
        _poll_markers = self.poll_markers
        _potato = self.potato
        _proto_map = self.proto_map
        _push_brain = self.push_brain
        _push_psd = self.push_psd
        _push_spec = self.push_spec
        _push_topo = self.push_topo
        _snr_frange = self.snr_frange
        _stamp_lead = self.stamp_lead
        _track_latency = self.track_latency
        _trial_mods = self.trial_mods
        brain_queue = self.brain_queue
        combined_name = self.combined_name
        combiner = self.combiner
        conn_queue = self.conn_queue
        duration = self.duration
        estimate_delays = self.estimate_delays
        gate_conditions = self.gate_conditions
        hist_queue = self.hist_queue
        mods = self.mods
        monitors = self.monitors
        modalities = self.modalities
        nf_queue = self.nf_queue
        senders = self.senders
        psd_queue = self.psd_queue
        raw_queue = self.raw_queue
        signal_smoothing = self.signal_smoothing
        spec_queue = self.spec_queue
        specs = self.specs
        topo_queue = self.topo_queue
        track_artifact_rate = self.track_artifact_rate
        track_snr = self.track_snr
        winsize = self.winsize
        zscore_normalize = self.zscore_normalize
        zscore_warmup = self.zscore_warmup
        # `sess.done` is the only way the Qt loop learns the run is over
        # (`_pump_signal`): nothing may escape from here.
        try:
            t_start = _now()
            sess.op_t_start = t_start
            # 50 % overlap: consecutive estimates share half their data.
            _hop = max(1, rt.window_size_s // 2)

            while _now() < t_start + duration and not sess.stop.is_set():
                sess.commit()
                # Wait half a window, flushing raw samples to the display; from the last
                # window's end, so onsets drift from index * hop.
                _t_hop = _now()
                _hop_dur = _hop / rt._sfreq
                while _now() < _t_hop + _hop_dur:
                    if _now() >= t_start + duration or sess.stop.is_set():
                        break
                    if raw_queue is not None:
                        n_avail = rt.stream.n_new_samples
                        if n_avail >= max(1, int(0.033 * rt._sfreq)):
                            try:
                                # All good channels, as RawPlot shows; a little more than is
                                # new, and _feed_raw keeps the new.
                                _n_read = n_avail + max(1, int(0.05 * rt._sfreq))
                                _feed_raw(*rt._read_window(_n_read / rt._sfreq))
                            except Exception:
                                # Display only, but an empty viewer must not be
                                # the only sign: report the first failure.
                                if not sess.raw_feed_warned:
                                    sess.raw_feed_warned = True
                                    logger.warning("Feeding the raw viewer failed.", exc_info=True)
                    # Outside the raw_queue guard: markers must be drained even
                    # with no viewer open, or the ring buffer overflows.
                    _poll_markers()
                    time.sleep(0.005)

                tic = time.time()
                # One fetch for the analysis and the displays: a second get_data would reset
                # the count the raw feed reads and drop samples from the viewer.
                _block, _ts_block = rt._read_window(winsize, all_channels=True)
                _gedai_last = None if _causal_gedai is None else _causal_gedai.last_timestamp
                if (
                    _gedai_last is not None
                    and _ts_block.size
                    and _ts_block[0] > _gedai_last + 1.5 / rt._sfreq
                ):
                    # Causal GEDAI needs every sample once: after a long hop, read back to the
                    # last it cleaned (both times are the stream's).
                    _back = _ts_block[-1] - _gedai_last + 2.0 / rt._sfreq
                    _bufsize = float(getattr(rt, "bufsize", 0) or winsize)
                    _block, _ts_block = rt._read_window(min(_back, _bufsize), all_channels=True)
                _win_all, _ts = (
                    _block[:, -rt.window_size_s :],
                    _ts_block[-rt.window_size_s :],
                )
                _t_read = _now()
                data = _win_all[_pick_rows]
                if raw_queue is not None:
                    _feed_raw(_win_all[_good_rows], _ts)  # what this read took
                if estimate_delays:
                    sess.acq_delays.append(time.time() - tic)
                if data.shape[1] != rt.window_size_s:
                    # Only when the buffer cannot supply a whole window: winsize above bufsize,
                    # or the session's start.
                    sess.n_short += 1
                    if not sess.short_warned:
                        sess.short_warned = True
                        logger.warning(
                            "Analysis window has %d samples, expected %d — dropping it. "
                            "If this repeats, winsize (%.3f s) likely exceeds the stream "
                            "buffer (%.3f s).",
                            data.shape[1],
                            rt.window_size_s,
                            winsize,
                            float(getattr(rt, "bufsize", 0) or 0),
                        )
                    continue

                _gedai_clean = None
                if _causal_gedai is not None:
                    art_tic = time.time()
                    corrected = _causal_gedai.update(_block[_pick_rows], _ts_block)
                    if corrected is None:
                        continue
                    _gedai_clean, data, _ts = corrected
                    if estimate_delays:
                        sess.art_delays.append(time.time() - art_tic)

                # `_ts` is preallocated with zeros: take the onset from the tail, which the
                # hop wait guarantees is real.
                _t_end = float(_ts[-1]) if _ts.size else 0.0
                _win_dur = data.shape[1] / rt._sfreq
                # For protocols that time themselves: None while the window's
                # time is unknown, so they fall back to their own clock.
                _t_proto = _t_end if _t_end > 0.0 else None
                if _t_end > 0.0:
                    _onset = _t_end - (data.shape[1] - 1) / rt._sfreq
                else:
                    # Still zeros: NaN, as another clock would shift this window's onset.
                    _onset = float("nan")
                sess.win_onsets.append(_onset)
                sess.win_durations.append(_win_dur)

                # Again, now the window's end is known: the hop wait's last poll can be 5 ms
                # stale.
                _poll_markers()
                # The newest marker at or before this window's end, not the latch: the poll
                # also takes markers past `_t_end`. An unknown end keeps the latch.
                if _t_end > 0.0:
                    _condition = (
                        _marker_start_condition if _t_end <= _marker_reader.start_end else None
                    )
                    for _t_m, _c_m in reversed(sess.markers):
                        if _t_m <= _t_end:
                            _condition = (
                                _marker_labels.get(_c_m, str(_c_m))
                                if _t_end <= _marker_reader.end_of((_t_m, _c_m))
                                else None
                            )
                            break
                else:
                    _condition = sess.marker_latch
                # Each marker counts once, in the first window ending at or after it.
                # `sess.markers` is in time order.
                _n_win_markers = _n_in_span = 0
                _win_labels = set()
                if _t_end > 0.0:
                    while (
                        sess.n_counted < len(sess.markers)
                        and sess.markers[sess.n_counted][0] <= _t_end
                    ):
                        _t_m, _c_m = sess.markers[sess.n_counted]
                        # Those from setup or a dropped window are counted, but are no
                        # sign of a fast trial rate.
                        _n_in_span += _t_m >= _onset
                        _win_labels.add(_marker_labels.get(_c_m, str(_c_m)))
                        sess.n_counted += 1
                        _n_win_markers += 1
                if _n_in_span > 1 and not sess.marker_warned:
                    sess.marker_warned = True
                    logger.warning(
                        "%d markers arrived within one analysis window. The trial "
                        "rate is outrunning the neurofeedback cadence, so only the "
                        "last one labels the window.",
                        _n_in_span,
                    )
                sess.op_condition = _condition
                if _n_win_markers:
                    _started = [
                        m
                        for m, _tm in _trial_mods.items()
                        if _tm is None or not _win_labels.isdisjoint(_tm)
                    ]
                    sess.trial_pending.update(_started)
                    sess.trial_armed.update(dict.fromkeys(_started, sess.n_total_windows))
                # The protocols judging this window: a per-condition entry picks its own.
                _active = {m: _protocol_for(p, _condition) for m, p in _proto_map.items()}
                _in_gate = gate_conditions is None or _condition in gate_conditions
                if not _in_gate:
                    sess.n_gated += 1
                # Read once, so a window is withheld whole or not at all.
                _paused_now = sess.op_paused.is_set()
                _feedback_on = _in_gate and not _paused_now
                if self.has_op_panel:
                    sess.win_paused.append(int(_paused_now))
                    sess.n_paused += _paused_now
                if _marker_stream is not None:
                    # Only with a marker stream: else three empty columns in every table.
                    sess.win_conditions.append(_condition)
                    sess.win_marker_counts.append(_n_win_markers)
                    sess.win_gated.append(0 if _in_gate else 1)

                sess.n_total_windows += 1
                if self.has_op_panel or monitors:
                    # 0 good, 1 flat (under a thousandth of the artifact limit),
                    # 2 noisy (over it); channels without a limit count as good.
                    _ptp = np.ptp(data, axis=1)
                    _lim = np.where(np.isfinite(_artifact_limits), _artifact_limits, np.inf)
                    _flat = np.isfinite(_lim) & (_ptp < _lim * 1e-3)
                    sess.op_quality = np.where(_ptp > _lim, 2, np.where(_flat, 1, 0))
                if track_artifact_rate:
                    _flagged = bool(np.any(np.ptp(data, axis=1) > _artifact_limits))
                    sess.n_artifact_windows += _flagged
                    sess.win_artifact.append(int(_flagged))

                # The samples no earlier window kept, from what was kept: a rolled-back
                # window's go to the next. A zero timestamp is an unfilled buffer.
                if _ts.size == data.shape[1]:
                    _keep = _ts > 0
                    _last = next((e for e in reversed(sess.raw_ends) if np.isfinite(e)), None)
                    if _last is not None and _ts[-1] < _last - 0.5 / rt._sfreq:
                        # The stream's clock went back (a sender restarted): its own count tells
                        # what arrived since the last window.
                        if not sess.clock_back_warned:
                            sess.clock_back_warned = True
                            logger.warning(
                                "The stream's timestamps went back %.2f s; the saved raw "
                                "file continues from there.",
                                _last - _ts[-1],
                            )
                        _n_new = max(1, rt.window_size_s // 2)
                        if sess.arrived_prev is not None:
                            _n_new = max(
                                _n_new, getattr(rt, "_samples_arrived", 0) - sess.arrived_prev
                            )
                        _keep[: -min(_n_new, _keep.size)] = False
                    elif _last is not None:
                        _keep &= _ts > _last + 0.5 / rt._sfreq
                    sess.raw_chunks.append(data[:, _keep].copy())
                    sess.arrived_prev = getattr(rt, "_samples_arrived", 0)
                    _kept_ts = _ts[_keep]
                    sess.raw_starts.append(float(_kept_ts[0]) if _kept_ts.size else float("nan"))
                    sess.raw_ends.append(float(_kept_ts[-1]) if _kept_ts.size else float("nan"))
                else:  # no times: a hop's worth, as the windows advance by one
                    sess.raw_chunks.append(data[:, -max(1, rt.window_size_s // 2) :].copy())
                    sess.raw_starts.append(float("nan"))
                    sess.raw_ends.append(float("nan"))
                if _channel_detector is not None:
                    _found = _channel_detector.update(data)
                    # A score over less than a full history is one window's verdict:
                    # a transient at the start would name a channel bad for good.
                    if _channel_detector.n_windows_ < _channel_detector.history_windows:
                        _found = ()
                    for _ch in _found:
                        if _ch not in sess.bad_found:
                            sess.bad_found[_ch] = sess.n_total_windows - 1
                            logger.warning(
                                "Channel %s looks bad from window %d on. It stays in "
                                "the analysis; check its electrode.",
                                _ch,
                                sess.n_total_windows - 1,
                            )
                # Before correction, as the potato was fitted: a corrected window's
                # covariance is not the baseline's (Maxwell's is not even full rank).
                _rejected = _potato is not None and not _potato.detect(data)[0]
                data = _gedai_clean if _gedai_clean is not None else _correct(data, _ts)
                if _potato is not None:
                    sess.win_rejected.append(int(_rejected))
                    sess.n_rejected += _rejected

                _crossed_map: dict = {}  # the protocols that judged this window
                if _rejected:
                    # Nothing computed, sent or learned from: NaN keeps every series one
                    # value per window, and the files write it as n/a.
                    if track_snr:
                        sess.snr_data.append(float("nan"))
                    for m in mods:
                        sess.nf_data[m].append(float("nan"))
                        if m in _proto_map:
                            sess.reward_data[m].append(0.0)
                            sess.rewarded_data[m].append(0)
                    if combiner is not None:
                        sess.nf_data[combined_name].append(float("nan"))
                        if combined_name in _proto_map:
                            sess.reward_data[combined_name].append(0.0)
                            sess.rewarded_data[combined_name].append(0)
                    sess.win_crossed.append({})  # judged by none
                else:
                    if track_snr:
                        from mne_rt._spectral import compute_bandpower

                        # Each channel's share of its own power; a flat channel has
                        # none (0/0), so it is left out rather than make it n/a.
                        with np.errstate(invalid="ignore", divide="ignore"):
                            _sig = compute_bandpower(data, rt._sfreq, _snr_frange, method="welch")
                            _all = compute_bandpower(
                                data, rt._sfreq, (0.5, rt._sfreq / 2 - 1), method="welch"
                            )
                        _live = np.isfinite(_sig) & np.isfinite(_all)
                        if _live.any():
                            _noise = _all[_live].mean() - _sig[_live].mean()
                            sess.snr_data.append(
                                float(10.0 * np.log10(_sig[_live].mean() / (abs(_noise) + 1e-300)))
                            )
                        else:
                            sess.snr_data.append(float("nan"))

                    futures = [
                        rt.executor.submit(modalities[i].timed, data) for i in range(len(specs))
                    ]
                    _conn_snap: dict = {}
                    for m, fut in zip(mods, futures):
                        nf_val, m_delay = fut.result()
                        if conn_queue is not None and isinstance(nf_val, EdgeValues):
                            _conn_snap[m] = _edge_snapshot(nf_val, time.monotonic())
                        if m in _trial_mods:
                            # A NaN window cannot be the reference: the next finite one is.
                            if m in sess.trial_pending and np.isfinite(nf_val):
                                sess.trial_ref[m] = float(nf_val)
                                sess.trial_pending.discard(m)
                                sess.ema.pop(m, None)  # no smoothing across trials
                                _late = sess.n_total_windows - 1 - sess.trial_armed.get(m, 0)
                                if _late and not sess.trial_late_warned:
                                    # Silent, the shifts would look measured from the cue.
                                    sess.trial_late_warned = True
                                    logger.warning(
                                        "%s's trial reference is from %d window(s) after "
                                        "its trial began: the first had no value or were "
                                        "rejected, so the trial's shifts start from there. "
                                        "Reported once per run.",
                                        m,
                                        _late,
                                    )
                            nf_val = (
                                float("nan")
                                if m in sess.trial_pending
                                else float(nf_val) - sess.trial_ref[m]
                            )
                        if not np.isfinite(nf_val):
                            # Recorded as no value, and left out of the smoothing, the
                            # z-score and the protocol: folded into their state, one NaN
                            # makes every later value NaN.
                            sess.nf_data[m].append(float("nan"))
                            if m in _proto_map:
                                sess.reward_data[m].append(0.0)
                                sess.rewarded_data[m].append(0)
                            if estimate_delays:
                                sess.meth_delays[m].append(m_delay)
                            continue
                        nf_val = _apply_zscore(m, float(nf_val))
                        # EMA smoothing: seed on the first window, and again on the first
                        # z-scored one, as the warm-up's values are in native units.
                        if m not in sess.ema or (zscore_normalize and sess.z_n[m] == zscore_warmup):
                            sess.ema[m] = nf_val
                        else:
                            nf_val = (
                                signal_smoothing * nf_val + (1.0 - signal_smoothing) * sess.ema[m]
                            )
                            sess.ema[m] = nf_val
                        sess.nf_data[m].append(nf_val)
                        if m in _proto_map:
                            # Per modality: before its zscore_warmup windows the value is still
                            # in native units and must not meet a z-score threshold.
                            _m_warm = not zscore_normalize or sess.z_n[m] >= zscore_warmup
                            if _feedback_on and _m_warm and _active[m] is not None:
                                sess.note_protocol(_active[m])
                                _crossed, _mag = evaluate_protocol(_active[m], nf_val, _t_proto)
                                sess.reward_data[m].append(_mag if _crossed else 0.0)
                                sess.rewarded_data[m].append(int(bool(_crossed)))
                                _crossed_map[m] = _crossed
                            else:
                                # Not evaluated: how a stateful protocol skips. The placeholder
                                # keeps the list aligned with nf_data[m].
                                sess.reward_data[m].append(0.0)
                                sess.rewarded_data[m].append(0)
                        if estimate_delays:
                            sess.meth_delays[m].append(m_delay)

                    if _conn_snap:
                        try:
                            conn_queue.put_nowait(_conn_snap)
                        except _queue.Full:
                            pass  # the viewer is behind: this window is not shown
                    _parts = None  # each modality's part of the combined value, for NFPlot
                    if combiner is not None:
                        # Hold at 0.0 until every feature is normalised, as ZScoredNormCombiner
                        # does: combining during warmup would mix native units.
                        _warm = not zscore_normalize or all(
                            sess.z_n[m] >= zscore_warmup for m in mods
                        )
                        _snap = None
                        if _warm:
                            _snap = {m: sess.nf_data[m][-1] for m in mods}
                        if _snap is not None and not all(np.isfinite(list(_snap.values()))):
                            # A part with no value: none combined, and the combiner's
                            # state (a warm-up buffer, a fit) left as it was.
                            _mixed = float("nan")
                            _snap = None
                        elif _snap is not None:
                            try:
                                _mixed = float(combiner.combine(_snap))
                            except Exception:
                                # User-supplied code; a raise here would skip
                                # sess.done.set() below and hang the Qt loop.
                                logger.exception(
                                    "%s.combine() failed; using 0.0 for this window.",
                                    type(combiner).__name__,
                                )
                                _mixed = 0.0
                                _snap = None  # no parts of a value not computed
                        else:
                            _mixed = 0.0
                        if _snap is not None and self.has_nf_plot:
                            _parts = _combiner_parts(combiner, _snap, mods)
                        sess.nf_data[combined_name].append(_mixed)
                        if (
                            _snap is not None
                            and not (
                                isinstance(combiner, ZScoredNormCombiner)
                                and not combiner._warmed_up
                            )
                            and _feedback_on
                            and _active.get(combined_name) is not None
                        ):
                            sess.note_protocol(_active[combined_name])
                            _crossed, _mag = evaluate_protocol(
                                _active[combined_name], _mixed, _t_proto
                            )
                            sess.reward_data[combined_name].append(_mag if _crossed else 0.0)
                            sess.rewarded_data[combined_name].append(int(bool(_crossed)))
                            _crossed_map[combined_name] = _crossed
                        elif combined_name in _proto_map:
                            sess.reward_data[combined_name].append(0.0)
                            sess.rewarded_data[combined_name].append(0)

                    _vals = [sess.nf_data[m][-1] for m in _display_mods]
                    # The live line shows the level the next window must beat; the
                    # history keeps the one each window was judged against.
                    _threshs = [
                        getattr(_active[m], "current_threshold", None) if m in _active else None
                        for m in _display_mods
                    ]
                    _judged = [
                        judged_threshold(_active[m]) if m in _crossed_map else None
                        for m in _display_mods
                    ]
                    _rewards = [_crossed_map.get(m) for m in _display_mods]
                    sess.win_crossed.append(dict(_crossed_map))
                    if self.has_nf_plot:
                        hist_queue.put((_rewards, _judged, _now()))
                    # The parts ride with the values, ramped with them by the pump
                    # and split off there; _vals itself goes to OSC and LSL as is.
                    _queued = _vals
                    if combiner is not None:
                        _queued = _vals + (_parts or [float("nan")] * len(mods))
                    if _paused_now:
                        # The participant's display shows a gap, not the signal.
                        _queued = [float("nan")] * len(_queued)
                    try:
                        nf_queue.put_nowait((_queued, _threshs, _rewards))
                    except _queue.Full:
                        pass

                _send = _feedback_on and not _rejected
                if _track_latency and _t_end > 0.0:
                    sess.lat_read.append(_t_read - _t_end + _stamp_lead)
                for sender, names in senders if _send else ():
                    try:
                        # A new list each: a sender may change it, as 1.3's could.
                        sender.send_all(list(names), _vals)
                    except Exception:
                        # Feedback must never take acquisition down, but silence is worse:
                        # report the first failure.
                        if id(sender) not in sess.send_warned:
                            sess.send_warned.add(id(sender))
                            logger.warning(
                                "Sending feedback to %s failed; continuing without it.",
                                _sender_label(sender),
                                exc_info=True,
                            )

                if _track_latency and _t_end > 0.0 and _send:
                    sess.lat_out.append(_now() - _t_end + _stamp_lead)
                for m, _thr in sess.threshold_data.items():
                    _level = judged_threshold(_active[m]) if m in _crossed_map else None
                    _thr.append(float("nan") if _level is None else float(_level))
                # The feedback has reached the participant: the window is on record,
                # whatever the displays do.
                sess.commit()
                if (
                    topo_queue is not None
                    or brain_queue is not None
                    or psd_queue is not None
                    or spec_queue is not None
                ):
                    # Both displays show every good channel: `data` if picks are all of them,
                    # else the uncorrected window, as the corrector was fitted on picks only.
                    _full = data if _picks_all else _win_all[_good_rows]
                    _push_topo(_full)
                    _push_psd(_full)
                    # Unknown times are placed a hop after the last: no other clock.
                    _push_spec(_full, _t_end if _t_end > 0.0 else None)
                    _push_brain(_full)

        except BaseException as exc:
            with sess.commit_lock:
                abandoned = sess.abandoned.is_set()
                if not abandoned:
                    for _p in sess.rollback():
                        logger.warning(
                            "%s cannot undo a window: it keeps the failed one in its state.",
                            type(_p).__name__,
                        )
                    sess.acq_error.append(exc)
            if abandoned:
                logger.error("Acquisition failed after the run had ended.", exc_info=True)
                return
            # The traceback goes with the exception record_main re-raises; logged here
            # too, it printed twice.
            logger.error("Acquisition failed (%s: %s); ending the run.", type(exc).__name__, exc)
            logger.debug("Acquisition failure traceback", exc_info=True)
        finally:
            sess.done.set()
            # Here, so a session that ends any way at all, an error or an
            # interrupt included, leaves its final state.
            for _m in monitors:
                _m._detach()


def _sender_label(sender) -> str:
    """How the failure warning names a sender: its address or its stream."""
    try:  # in an except block of the send loop: it must not raise
        for attr in ("target", "stream_name"):
            value = getattr(sender, attr, None)
            if value is not None:
                return str(value)
        return repr(sender)
    except Exception:
        return type(sender).__name__
