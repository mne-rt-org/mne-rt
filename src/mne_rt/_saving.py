"""Saving a session: the JSON record, the BIDS files and the raw recording.

:class:`_SaveMixin` holds :class:`~mne_rt.RTStream`'s saving and loading, kept
apart from the connection and the real-time loop.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Literal, Optional, Union
from warnings import warn

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne import Report
from mne.io import RawArray

from mne_rt._logging import logger, verbose
from mne_rt._naming import split_modality
from mne_rt.tools.bids_io import _build_bids_stem, describe_nf_columns, write_nf_beh_tsv
from mne_rt.viz._labels import _label_for, _unit_for

_BASELINE_ID = "mne-rt baseline "


def _baseline_id(raw) -> Optional[str]:
    """The id record_baseline gave this baseline, ``None`` for one set by hand."""
    desc = (raw.info.get("description") or "") if raw is not None else ""
    return desc[len(_BASELINE_ID) :] if desc.startswith(_BASELINE_ID) else None


def _matching_verdicts(nf) -> dict:
    """Each feature's rewarded flags, where they match its saved magnitudes.

    ``reward_data`` set by hand after a session leaves the session's flags behind:
    they then describe other windows, and are left out.
    """
    reward = getattr(nf, "reward_data", {}) or {}
    return {
        m: v
        for m, v in (getattr(nf, "rewarded_data", {}) or {}).items()
        if m in reward and len(v) == len(reward[m])
    }


def _judged_mask(nf, m: str) -> Optional[list]:
    """Which windows ``m``'s protocol judged, while ``rewarded_data[m]`` is still
    the session's own list; None once it was replaced by hand, or before 1.4."""
    entry = (getattr(nf, "_judged", {}) or {}).get(m)
    flags = (getattr(nf, "rewarded_data", {}) or {}).get(m)
    if entry is None or entry[0] is not flags or len(entry[1]) != len(flags):
        return None
    return entry[1]


def _saved_verdicts(nf) -> tuple[dict, list]:
    """:func:`_matching_verdicts` as saved: 1 or 0 where the protocol judged the
    window, None (n/a) where it did not; and the modalities saved so."""
    out, masked = {}, []
    for m, v in _matching_verdicts(nf).items():
        mask = _judged_mask(nf, m)
        if mask is None:
            out[m] = [int(bool(x)) for x in v]
        else:
            out[m] = [int(bool(x)) if ok else None for x, ok in zip(v, mask)]
            masked.append(m)
    return out, masked


class _SaveMixin:
    """:meth:`~mne_rt.RTStream.save`, :meth:`~mne_rt.RTStream.load_nf_data` and
    the tables they write. Mixed into :class:`~mne_rt.RTStream`."""

    def _session_windows(self, *, with_t0: bool = False):
        """The per-window table: onsets, durations, and the marker columns.

        The counterpart of :meth:`_session_meta`, and shared for the same
        reason: :meth:`save` writes this into the JSON and the TSV, and
        :meth:`create_report` renders the column dictionary from it.  Building
        it twice is how the two come to describe different tables.

        Kept out of ``data``: everything there is treated as a modality — by
        ``meta["modalities"]``, ``meta["n_windows"]``, the TSV columns and
        ``TransferProtocol`` alike.
        """
        nf_data = getattr(self, "nf_data", {}) or {}
        # Only rows already in `data`: the daemon acquisition thread may still append.
        n_rows = max((len(v) for v in nf_data.values()), default=0)

        def _take(name):
            return list(getattr(self, name, []) or [])[:n_rows]

        onsets = _take("window_onsets")
        finite = [t for t in onsets if np.isfinite(t)]
        t0 = float(finite[0]) if finite else None
        windows: dict = {}
        if t0 is not None:
            windows = {
                # Session-relative, so the first window is exactly 0.0.
                # `None` where the stream had not timestamped the window yet.
                "onset": [None if not np.isfinite(t) else float(t - t0) for t in onsets],
                "duration": [float(d) for d in _take("window_durations")],
                # Absolute, for alignment against a stimulus log without
                # having to reapply the offset.
                "onset_lsl": [None if not np.isfinite(t) else float(t) for t in onsets],
            }
        # Even with every onset unknown the gate ran: this says why the subject got
        # nothing.
        conditions = _take("window_conditions")
        if conditions:
            windows["condition"] = conditions
            windows["n_markers"] = [int(v) for v in _take("window_marker_counts")]
            windows["gated"] = [int(v) for v in _take("window_gated")]
        paused = _take("window_paused")
        if paused:
            windows["paused"] = [int(v) for v in paused]
        rejected = _take("window_rejected")
        if rejected:
            windows["rejected"] = [int(v) for v in rejected]
        artifact = _take("window_artifact")
        if artifact:
            windows["artifact"] = [int(v) for v in artifact]
        return (windows, t0) if with_t0 else windows

    def _session_meta(self, *, start_iso: Optional[str] = None) -> dict:
        """Describe the session that just ran.

        The single source of truth for the ``meta`` block: :meth:`save` writes it
        into the JSON and :meth:`create_report` renders it into the HTML.  They
        used to be written independently, which is how a report can end up
        claiming something the saved record contradicts.

        Every field is read defensively, so this is also callable after a
        baseline-only session, where most of them do not exist yet.
        """
        nf_data = getattr(self, "nf_data", {}) or {}
        if start_iso is None and hasattr(self, "_session_start_time"):
            start_iso = self._session_start_time.isoformat()
        return {
            "subject_id": self.subject_id,
            "session": self.session,
            "data_type": self.data_type,
            "modalities": list(nf_data.keys()),
            # Instance name -> base modality, so a reader can group the
            # bands of one measure without knowing the separator.
            "modality_bases": {s.name: s.base for s in getattr(self, "_mod_specs", []) or []},
            "sfreq_hz": float(getattr(self, "_sfreq", 0)),
            "winsize_s": float(getattr(self, "winsize", 0)),
            "duration_s": float(getattr(self, "duration", 0)),
            "n_windows": {m: len(v) for m, v in nf_data.items()},
            "artifact_correction": str(self.artifact_correction),
            "artifact_rate": getattr(self, "artifact_rate", None),
            # None when not tracked, so a reader can tell "none" from "not checked".
            "bad_window_rate": getattr(self, "bad_window_rate", None),
            "bad_channels_found": getattr(self, "bad_channels_found", None),
            "hop_s": float(getattr(self, "winsize", 0)) / 2.0,
            # The stream's filters, and whether the baseline went through them, so
            # a reader can compare the two (SessionReplay does).
            "bandpass_hz": (
                [float(f) if f is not None else None for f in self.bandpass_freq]
                if getattr(self, "bandpass_freq", None) is not None
                else None
            ),
            "notch_hz": self._notch_freqs() if hasattr(self, "notch_freq") else [],
            "baseline_id": _baseline_id(getattr(self, "raw_baseline", None)),
            # Where the values went: none means no participant display got them.
            "feedback_outputs": getattr(self, "feedback_outputs", None),
            "baseline_filtered": (
                getattr(self, "raw_baseline", None) is not None
                and getattr(self, "_prefiltered_baseline", None) is self.raw_baseline
            ),
            "zscore_normalize": bool(getattr(self, "_zscore_normalize", False)),
            # Each feature on the baseline, for RunComparison; or why there is none.
            "baseline_reference": getattr(self, "_baseline_ref", None),
            "baseline_reference_note": getattr(self, "_baseline_ref_note", None),
            # Unconditional: when every window is dropped this is the
            # only durable record of why the session came out empty.
            "n_short_windows": int(getattr(self, "n_short_windows", 0)),
            # As for n_short_windows: when the gate never opened, the only record of why.
            "gate_conditions": getattr(self, "gate_conditions", None),
            "n_gated_windows": int(getattr(self, "n_gated_windows", 0)),
            "marker_id": dict(getattr(self, "marker_id", {}) or {}),
            "start_time": start_iso,
            "end_time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }

    def save(
        self,
        nf_data: bool = True,
        acq_delay: bool = True,
        artifact_delay: bool = True,
        method_delay: bool = True,
        raw_data: bool = False,
        bids_tsv: bool = False,
        format: Literal["json"] = "json",
        delay_include_trace: bool = False,
        disconnect: bool = True,
    ) -> dict[str, Path]:
        """Save session outputs and, by default, disconnect the LSL stream.

        All output files share the stem set at the start of
        :meth:`record_main` — see Notes for its shape. Two sessions saved
        without a ``run`` index **do** overwrite each other; pass ``run=`` to
        :meth:`record_main`, as :meth:`run_blocks` does.

        Parameters
        ----------
        nf_data : bool, default True
            Save feature time-series as
            ``beh/<stem>_beh.json``.  The JSON contains a
            ``"meta"`` block (subject, modalities, sfreq, duration, artifact
            correction, artifact rate, SNR, start/end timestamps) and a
            ``"data"`` block with per-modality value lists.  When
            ``track`` of :meth:`record_main` included ``"snr"``, the
            per-window SNR series is included in ``"data"`` under the key
            ``"snr_db"``.  For each modality with a protocol, ``"data"`` also
            holds ``"reward_<modality>"`` (the reward magnitude per window),
            ``"rewarded_<modality>"`` (1 when the window was rewarded, 0 when
            not, n/a when its protocol did not judge it) and
            ``"threshold_<modality>"`` (the threshold it was judged against).
        acq_delay : bool, default True
            Include acquisition-loop timing in the delays file (only
            written when ``estimate_delays=True`` was set in
            :meth:`record_main`).
        artifact_delay : bool, default True
            Include artifact-correction timing in the delays file.
        method_delay : bool, default True
            Include per-modality feature-extraction timing in the delays
            file.
        raw_data : bool, default False
            Save the pre-correction M/EEG acquired during the main
            session as ``eeg/<stem>_eeg.fif``.
        bids_tsv : bool, default False
            Additionally write a BIDS-compliant tab-separated values file
            ``beh/<stem>_beh.tsv`` alongside the JSON.
            Columns are: one per modality, the ``reward_``, ``rewarded_`` and
            ``threshold_`` columns of each modality with a protocol, and
            ``snr_db`` when available.  Each row is one
            analysis window.  This file passes a BIDS validator and can be
            loaded directly by EEGLAB, Fieldtrip, or any TSV reader.
        format : str, default "json"
            Serialisation format for NF data and delays.  Currently only
            ``"json"`` is supported.
        delay_include_trace : bool, default False
            Embed the full per-window delay trace (ms) in the delays JSON
            alongside the summary statistics.  Can be large for long sessions.
        disconnect : bool, default True
            Disconnect the stream once saved. ``False`` keeps it open for
            another :meth:`record_main` call; see Notes.

        Returns
        -------
        saved : dict[str, Path]
            Maps output type (``"nf_data"``, ``"nf_tsv"``, ``"delays"``,
            ``"raw"``) to the saved file path.  Only keys for files actually
            written are included.

        Raises
        ------
        ValueError
            If ``format`` is not ``"json"``. Nothing is written and the stream
            stays connected.

        Notes
        -----
        Output filenames are built from the BIDS stem
        ``sub-<ID>_ses-<session>_task-neurofeedback``, plus a ``_run-<NN>``
        entity when :meth:`record_main` was given one.

        Disconnects the LSL stream as a side effect, because the stream is not
        normally needed once the session ends.  Pass ``disconnect=False`` to
        keep it — :meth:`run_blocks` does, since a block is not the end of the
        session.  Note the mock player is *stopped* rather than paused, and
        :meth:`connect_to_lsl` builds a new one, so a disconnected mock session
        cannot be resumed by reconnecting the stream alone.

        Examples
        --------
        :meth:`record_main` saves on its own; call this to save again, with
        other outputs::

            paths = nf.save(raw_data=True, bids_tsv=True, disconnect=False)
            paths["nf_data"]  # the session JSON
        """
        # Before anything else, so a bad value neither disconnects the stream
        # nor writes a JSON file the caller did not ask for.
        if format != "json":
            raise ValueError(f'`format` must be "json", the only one supported; got {format!r}.')
        if disconnect:
            self._disconnect()

        self._ensure_dirs()

        # With the `task-` and any `run-` entity; the fallback, for save() without
        # record_main(), builds the same.
        stem = getattr(
            self,
            "_session_stem",
            _build_bids_stem(self.subject_id, self.session, "neurofeedback", None),
        )
        saved: dict[str, Path] = {}

        # helpers

        def _summarize(vals: list, include_trace: bool = False) -> dict:
            """Convert a list of wall-clock seconds to a ms summary dict."""
            if not vals:
                return {"n": 0}
            arr = np.asarray(vals, dtype=float) * 1000.0
            out: dict = {
                "mean_ms": round(float(arr.mean()), 4),
                "std_ms": round(float(arr.std()), 4),
                "min_ms": round(float(arr.min()), 4),
                "max_ms": round(float(arr.max()), 4),
                "p95_ms": round(float(np.percentile(arr, 95)), 4),
                "n": int(len(arr)),
            }
            if include_trace:
                out["trace_ms"] = [round(v, 4) for v in arr.tolist()]
            return out

        def _ser(v: Any) -> Any:
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, (np.floating, np.integer)):
                v = float(v)
            if isinstance(v, float) and not np.isfinite(v):
                return None  # JSON has no NaN: a rejected window's value is missing
            return v

        # feature time-series

        if nf_data and hasattr(self, "nf_data"):
            start_iso = (
                self._session_start_time.isoformat()
                if hasattr(self, "_session_start_time")
                else None
            )
            payload: dict = {
                "meta": self._session_meta(start_iso=start_iso),
                "data": {m: [_ser(v) for v in vals] for m, vals in self.nf_data.items()},
            }
            # Per-window timing, kept out of `data`, where everything is a modality.
            # Truncated to the rows in `data`: the acquisition thread may still append.
            _windows, _t0 = self._session_windows(with_t0=True)
            if _t0 is not None:
                payload["meta"]["t0_lsl"] = _t0
                # The acquisition stream's own LSL clock. With a remote sender and
                # no clocksync this is the sender's, not this host's.
                payload["meta"]["clock"] = "lsl_stream_clock"
            if _windows:
                payload["windows"] = _windows
            if getattr(self, "_raw_chunks", None):
                # Where the saved raw file starts on the stream's clock, to place it
                # against the windows' onset_lsl.
                _, payload["meta"]["raw_t0_lsl"], payload["meta"]["raw_t1_lsl"] = self._raw_layout()
            # The markers as received: one in a dropped short window is in no column
            # above.
            _markers = list(getattr(self, "markers", []) or [])
            if _markers:
                payload["markers"] = {
                    "onset_lsl": [_ser(t) for t, _ in _markers],
                    "code": [int(c) for _, c in _markers],
                }
            # The operator panel's pauses, marks, notes and end, on the same clock.
            _op = list(getattr(self, "operator_events", []) or [])
            if _op:
                payload["operator"] = {
                    "onset_lsl": [_ser(t) for t, _, _ in _op],
                    "kind": [k for _, k, _ in _op],
                    "text": [x for _, _, x in _op],
                }

            snr = getattr(self, "snr_data", [])
            if snr:
                payload["data"]["snr_db"] = [_ser(v) for v in snr]
            reward = getattr(self, "reward_data", {})
            for m, vals in reward.items():
                if vals:
                    payload["data"][f"reward_{m}"] = [_ser(v) for v in vals]
            rewarded, masked = _saved_verdicts(self)
            for m, vals in rewarded.items():
                if vals:
                    payload["data"][f"rewarded_{m}"] = vals
            if masked:
                # Whose rewarded_ marks a window not judged n/a: there a 0 is a 0.
                payload["meta"]["rewarded_unjudged"] = masked
            threshold = getattr(self, "threshold_data", {}) or {}
            for m, vals in threshold.items():
                if vals:
                    payload["data"][f"threshold_{m}"] = [_ser(v) for v in vals]
            payload["columns"] = describe_nf_columns(
                nf_data=self.nf_data,
                windows=payload.get("windows"),
                reward=reward,
                snr=snr,
                meta=payload["meta"],
                threshold=threshold,
                rewarded=rewarded,
            )
            p = self.subject_dir / "beh" / f"{stem}_beh.json"
            with open(p, "w") as fh:
                json.dump(payload, fh, indent=2)
            saved["nf_data"] = p

            if bids_tsv:
                tsv_p = self.subject_dir / "beh" / f"{stem}_beh.tsv"
                # sidecar=False: BIDS would name it `<stem>_beh.json`, the payload's own
                # filename, so the descriptions go into the payload, under "columns".
                write_nf_beh_tsv(
                    tsv_p,
                    nf_data=self.nf_data,
                    windows=payload.get("windows"),
                    reward=reward,
                    snr=snr,
                    threshold=threshold,
                    rewarded=rewarded,
                    sidecar=False,
                    meta=payload["meta"],
                )
                saved["nf_tsv"] = tsv_p

        # Timing / delay statistics

        if getattr(self, "estimate_delays", False) and (
            acq_delay or artifact_delay or method_delay
        ):
            delays_payload: dict = {}
            if acq_delay and hasattr(self, "acq_delays"):
                delays_payload["acquisition"] = _summarize(self.acq_delays, delay_include_trace)
            if artifact_delay and hasattr(self, "artifact_delays"):
                delays_payload["artifact_correction"] = _summarize(
                    self.artifact_delays, delay_include_trace
                )
            if acq_delay and hasattr(self, "latencies"):
                delays_payload["latency"] = {
                    k: _summarize(v, delay_include_trace) for k, v in self.latencies.items()
                }
            if method_delay and hasattr(self, "method_delays"):
                delays_payload["methods"] = {
                    m: _summarize([float(v) for v in vals], delay_include_trace)
                    for m, vals in self.method_delays.items()
                }
            p = self.subject_dir / "delays" / f"{stem}_delays.json"
            with open(p, "w") as fh:
                json.dump(delays_payload, fh, indent=2)
            saved["delays"] = p

        # Raw M/EEG (pre-correction)

        if raw_data:
            chunks = getattr(self, "_raw_chunks", None)
            if chunks:
                raw_all, _, skips = self._continuous_raw()
                # The analysed channels: `picks`, bads left out.
                raw_nf = RawArray(raw_all, self._acquired_info(), verbose=False)
                if skips:
                    raw_nf.set_annotations(
                        mne.Annotations(
                            [a for a, _ in skips], [d for _, d in skips], "BAD_ACQ_SKIP"
                        )
                    )
                p = self.subject_dir / "eeg" / f"{stem}_eeg.fif"
                raw_nf.save(p, overwrite=True, verbose=False)
                saved["raw"] = p
            else:
                warn(
                    "save(raw_data=True) but no raw chunks were accumulated. "
                    "Did record_main() complete successfully?",
                    RuntimeWarning,
                    stacklevel=2,
                )

        return saved

    def _raw_layout(self) -> tuple[list, Optional[float], Optional[float]]:
        """The kept pieces in order, each with the zeros to put before it.

        Returns ``([(piece, n_zeros), ...], t0, t1)``: the stream times of the
        recording's first and last samples, ``None`` if no piece was timed. A
        gap is measured from the previous timed piece's last sample, so clock
        drift and jitter do not open one; a clock that goes back opens none, and
        a jump longer than the session is the clock's, not a stall, so it is not
        filled either.
        """
        chunks = list(getattr(self, "_raw_chunks", []) or [])
        n_pieces = len(chunks)
        starts = (list(getattr(self, "_raw_starts", []) or []) + [np.nan] * n_pieces)[:n_pieces]
        ends = (list(getattr(self, "_raw_ends", []) or []) + [np.nan] * n_pieces)[:n_pieces]
        sfreq = float(self._sfreq)
        longest = (float(getattr(self, "duration", 0) or 0) + 60.0) * sfreq
        layout, t0, n, last_end = [], None, 0, None
        for chunk, start, end in zip(chunks, starts, ends):
            if not chunk.shape[1]:
                continue
            zeros = 0
            if np.isfinite(start):
                if t0 is None:
                    t0 = float(start) - n / sfreq  # untimed pieces before it come first
                if last_end is not None:
                    zeros = max(0, int(round((start - last_end) * sfreq)) - 1)
                if zeros > longest:
                    logger.warning(
                        "The stream's clock jumped %.0f s, longer than the session; the "
                        "saved raw file joins the samples on either side.",
                        zeros / sfreq,
                    )
                    zeros = 0
            layout.append((chunk, zeros))
            n += zeros + chunk.shape[1]
            if np.isfinite(end):
                last_end = float(end)
        return layout, t0, last_end

    def _continuous_raw(self) -> tuple[np.ndarray, Optional[float], list]:
        """The session's recording from the kept pieces, each at its time.

        Returns ``(data, t0, skips)``: the samples, the stream time of the first
        (``None`` if no piece was timed), and ``(onset, duration)`` in seconds
        of each gap the session did not read, filled with zeros.
        """
        layout, t0, _ = self._raw_layout()
        sfreq = float(self._sfreq)
        n_ch = layout[0][0].shape[0] if layout else 0
        # One allocation: a long session's recording is the largest thing saved.
        data = np.zeros((n_ch, sum(z + c.shape[1] for c, z in layout)))
        skips, n = [], 0
        for chunk, zeros in layout:
            if zeros:
                skips.append((n / sfreq, zeros / sfreq))
                n += zeros
            data[:, n : n + chunk.shape[1]] = chunk
            n += chunk.shape[1]
        return data, t0, skips

    @classmethod
    def load_nf_data(cls, path: Union[str, Path]) -> dict:
        """Load a saved NF data file produced by :meth:`save`.

        Parameters
        ----------
        path : str | Path
            Path to a ``*_nf.json`` file.

        Returns
        -------
        payload : dict
            Dict with two keys:

            * ``"meta"`` — session metadata: subject ID, session
              type, modalities, sfreq, winsize, duration, n_windows,
              artifact correction, start/end timestamps.
            * ``"data"`` — ``{modality: [values, …]}`` per-modality lists.

        Examples
        --------
        >>> d = RTStream.load_nf_data("subjects/sub-sub01/ses-01/beh/sub-sub01_ses-01_task-neurofeedback_beh.json")
        >>> import numpy as np
        >>> alpha = np.array(d["data"]["sensor_power"])
        >>> print(f"Mean alpha power: {alpha.mean():.3e}")
        >>> print(f"Session sfreq: {d['meta']['sfreq_hz']} Hz")
        """
        with open(Path(path)) as fh:
            return json.load(fh)
