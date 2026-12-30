"""A session's HTML report.

:class:`_ReportMixin` holds :meth:`~mne_rt.RTStream.create_report` and the
sections and figures it is built from.
"""

from __future__ import annotations

import datetime
import html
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
from mne_rt._naming import SOURCE_MODALITIES, split_modality
from mne_rt._saving import _judged_mask, _matching_verdicts
from mne_rt.tools.bids_io import _build_bids_stem, describe_nf_columns, write_nf_beh_tsv
from mne_rt.viz._labels import _label_for, _unit_for


class _ReportMixin:
    """:meth:`~mne_rt.RTStream.create_report`. Mixed into :class:`~mne_rt.RTStream`."""

    # report helpers

    def _report_runs(self, report, modalities: list) -> None:
        """The subject's neurofeedback runs up to this one, compared, if there
        are at least two."""
        from mne_rt import _runs

        try:
            files, labels, starts = _runs.subject_runs(
                self.subject_dir.parent, bids_task="neurofeedback"
            )
        except ValueError as err:  # several subjects in one folder, say
            logger.info("The report has no run comparison: %s", err)
            return
        stem = getattr(self, "_session_stem", None)
        this = self.subject_dir / "beh" / f"{stem}_beh.json" if stem else None
        started = self._session_meta().get("start_time")
        # Its file, unless an earlier recording under the same name (no run=)
        # is still there: then this one is not saved yet.
        k = files.index(this) if this is not None and this in files else None
        if k is not None and started and starts[k] and starts[k] != started:
            k = None
        if k is not None:
            keep = list(range(k + 1))
        else:  # not saved yet: the runs recorded before it (a file with no time, before 1.4)
            this = None
            keep = [i for i, t in enumerate(starts) if not started or not t or t < started]
        files, labels = [files[i] for i in keep], [labels[i] for i in keep]
        if len(files) < 2:
            return
        try:
            runs = _runs.load_runs(files, labels)
        except (OSError, ValueError) as err:
            logger.warning("The report has no run comparison: %s", err)
            return
        shared = [m for m in modalities if all(m in r._mods for r in runs)]
        if not shared:
            return
        m = shared[-1] if getattr(self, "_combined_name", None) in shared else shared[0]
        conds = _runs.conditions(runs)
        task, rest = _runs.task_and_rest(conds, None, None)
        # A run with no rewards for the feature had no feedback: a transfer run.
        transfer = np.array([m not in r._rewarded for r in runs])
        n = len(runs)
        rows = _runs.table_rows(
            runs,
            runs,
            m,
            conds=conds,
            task=task,
            rest=rest,
            transfer=transfer,
            offsets=[0.0] * n,
            align=None,
            values="As recorded",
        )

        def fmt(v, spec):
            return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else spec % v

        header = ("Run", "Reward rate", *(f"in {c}" for c in conds), "Task − rest (d)")
        table = [
            (
                r["run"]
                + (" (no feedback)" if r["transfer"] else "")
                + (" ← this run" if this is not None and k == n - 1 else ""),
                fmt(r["reward_rate_%"], "%.0f%%"),
                *(fmt(r[f"reward_rate_{c}_%"], "%.0f%%") for c in conds),
                fmt(r["cohen_d"], "%+.2f"),
            )
            for k, r in enumerate(rows)
        ]
        d = np.array([r["cohen_d"] for r in rows], dtype=float)
        rate = np.array([r["reward_rate_%"] for r in rows], dtype=float)
        x = np.arange(n)
        fig, (ax_d, ax_r) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
        fb = ~transfer & np.isfinite(d)
        ax_d.axhline(0.0, color="0.7", lw=1)
        ax_d.plot(x[fb], d[fb], "o", color="0.15", ms=7)
        ax_d.plot(
            x[transfer & np.isfinite(d)],
            d[transfer & np.isfinite(d)],
            "o",
            mfc="white",
            mec="0.15",
            ms=7,
        )
        s_d, b_d = _runs.slope(d, ~transfer)
        if np.isfinite(s_d):
            fx = np.array([x[fb].min(), x[fb].max()])
            ax_d.plot(fx, b_d + s_d * fx, "--", color="0.4", lw=1)
        ax_d.set_title(
            f"Regulation effect, {task} − {rest} (Cohen's d)"
            + (f"\nslope {round(s_d, 2) + 0.0:+.2f} per run" if np.isfinite(s_d) else ""),
            fontsize=10,
        )
        ax_r.bar(x[np.isfinite(rate)], rate[np.isfinite(rate)], color="0.55", width=0.6)
        s_r, _ = _runs.slope(rate, ~transfer)
        ax_r.set_ylim(0, 100)
        for k in np.flatnonzero(transfer):
            ax_r.text(k, 2, "no\nfeedback", ha="center", va="bottom", fontsize=8, color="0.4")
        names = [r.label for r in runs]
        if this is not None:  # the run this report is about
            names[-1] += "\n(this run)"
        ax_r.set_title(
            "Reward rate (%)"
            + (f"\nslope {round(s_r, 1) + 0.0:+.1f} points per run" if np.isfinite(s_r) else ""),
            fontsize=10,
        )
        for ax in (ax_d, ax_r):
            ax.set_xticks(
                x,
                names,
                rotation=30 if n > 6 else 0,
                ha="right" if n > 6 else "center",
            )
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(-0.6, n - 0.4)
        caption = (
            f"{_label_for(m)} in each neurofeedback run of sub-{self.subject_id} saved so far, "
            "in the order recorded. The regulation effect compares the windows of "
            f"{task} with those of {rest} within each run; hollow points are runs without "
            "feedback, left out of the slope. Windows overlap and follow one another, so d "
            "describes a run and is no test."
            if task is not None and rest is not None
            else f"{_label_for(m)} in each neurofeedback run of sub-{self.subject_id} saved "
            "so far; the runs have no task and rest conditions to compare."
        )
        report.add_figure(
            fig=fig, title="Runs so far", caption=caption, section="Runs", tags=("runs",)
        )
        plt.close(fig)
        report.add_html(
            self._html_table(table, header=header),
            title="Runs so far (table)",
            section="Runs",
            tags=("runs",),
        )

    @staticmethod
    def _html_table(rows: list, *, header: Optional[tuple] = None) -> str:
        """Render ``[(label, value), ...]`` as a plain, readable HTML table.

        Cells are text, escaped: run labels, condition and channel names come
        from the user and the recording.
        """
        style = "border-collapse:collapse;margin:0.5em 0;font-size:0.95em"
        cell = "border:1px solid #ccc;padding:4px 10px"
        out = [f"<table style='{style}'>"]
        if header is not None:
            out.append(
                "<tr>"
                + "".join(
                    f"<th style='{cell};text-align:left'>{html.escape(str(h))}</th>" for h in header
                )
                + "</tr>"
            )
        for row in rows:
            out.append(
                "<tr>"
                + "".join(
                    f"<td style='{cell}'>{'' if v is None else html.escape(str(v))}</td>"
                    for v in row
                )
                + "</tr>"
            )
        out.append("</table>")
        return "".join(out)

    @staticmethod
    def _report_note(text: str, *, level: str = "info") -> str:
        """A coloured callout.  ``level`` is ``"info"``, ``"warn"`` or ``"bad"``."""
        colours = {
            "info": ("#eef4fb", "#2f6fad"),
            "warn": ("#fdf5e3", "#b8860b"),
            "bad": ("#fdecea", "#c0392b"),
        }
        bg, fg = colours.get(level, colours["info"])
        return (
            f"<div style='background:{bg};border-left:4px solid {fg};"
            f"padding:8px 12px;margin:0.6em 0'>{text}</div>"
        )

    def _report_times(self, n_rows: int) -> tuple:
        """Session-relative window onsets in seconds, and whether they are real.

        Returns ``(times, is_measured)``.  Real onsets come from
        :attr:`window_onsets`; the fallback is the nominal ``index * hop`` grid,
        which the acquisition loop is known to drift away from — so the caption
        has to say which one the reader is looking at.
        """
        onsets = list(getattr(self, "window_onsets", []) or [])[:n_rows]
        finite = [t for t in onsets if np.isfinite(t)]
        if finite:
            # One finite onset is enough: the unknown ones (routine at session start)
            # stay NaN rather than discard the measured times; save() writes None.
            t0 = finite[0]
            return np.asarray([t - t0 for t in onsets], dtype=float), True
        hop = float(getattr(self, "winsize", 1.0)) / 2.0
        return np.arange(n_rows, dtype=float) * hop, False

    def _report_condition_spans(self, times: np.ndarray) -> dict:
        """Contiguous ``{condition: [(start, stop), ...]}`` runs over the session."""
        conditions = list(getattr(self, "window_conditions", []) or [])[: len(times)]
        if not conditions or len(times) == 0:
            return {}
        # From the configured hop, not the first two onsets, either of which may be NaN.
        hop = float(getattr(self, "winsize", 1.0)) / 2.0 or 1.0
        spans: dict = {}
        run_start, run_label = times[0], conditions[0]
        for i in range(1, len(conditions) + 1):
            label = conditions[i] if i < len(conditions) else object()
            if label != run_label:
                stop = times[i - 1] + hop
                # A run bounded by a window whose onset is unknown cannot be
                # drawn; skip it rather than emitting a NaN-wide span.
                if run_label is not None and np.isfinite(run_start) and np.isfinite(stop):
                    spans.setdefault(str(run_label), []).append((float(run_start), float(stop)))
                if i < len(conditions):
                    run_start, run_label = times[i], label
        return spans

    def _report_timeline_figure(
        self, modalities: list, *, markers: bool = True, quality: bool = True
    ) -> tuple:
        """Markers, window states, features with rewards, and SNR on one time axis.

        Returns ``(fig, is_measured)``; ``fig`` is None when no row has data. See
        :meth:`_report_times`.
        """
        n_rows = max(
            (len(v) for v in (getattr(self, "nf_data", {}) or {}).values()),
            default=len(getattr(self, "window_onsets", []) or []),
        )
        times, measured = self._report_times(n_rows)
        hop = float(getattr(self, "winsize", 1.0)) / 2.0 or 1.0
        # Each window at its end: when its condition was read, its feature computed
        # and its reward given, so it lines up with the markers that caused them.
        times = times + 2 * hop
        spans = self._report_condition_spans(times - hop)
        gate = getattr(self, "gate_conditions", None) or []
        rewards = getattr(self, "reward_data", {}) or {}
        rewarded = _matching_verdicts(self)
        protocols = getattr(self, "_protocols", {}) or {}
        combined = getattr(self, "_combined_name", None)

        # Markers are on the stream's clock, so only the measured axis can place them.
        marker_list = list(getattr(self, "markers", []) or []) if markers and measured else []
        onsets = [t for t in (getattr(self, "window_onsets", []) or [])[:n_rows] if np.isfinite(t)]
        t0 = onsets[0] if onsets else 0.0
        inverse = {v: k for k, v in (getattr(self, "marker_id", {}) or {}).items()}
        codes = sorted({int(c) for _, c in marker_list})
        states = {
            name: np.asarray(flags[:n_rows], dtype=bool)
            for name, flags in (
                ("withheld by the gate", getattr(self, "window_gated", None)),
                ("paused by the operator", getattr(self, "window_paused", None)),
                ("rejected (bad window)", getattr(self, "window_rejected", None)),
                ("over the artifact limit", getattr(self, "window_artifact", None)),
            )
            if flags is not None and np.any(flags)
        }
        snr = list(getattr(self, "snr_data", []) or []) if quality else []

        rows = (
            (["markers"] if codes else [])
            + (["windows"] if states else [])
            + list(modalities)
            + (["snr"] if snr else [])
        )
        if not rows:
            return None, measured
        heights = [
            0.5 + 0.3 * len(codes)
            if r == "markers"
            else 0.4 + 0.3 * len(states)
            if r == "windows"
            else 1.6
            if r == "snr"
            else 2.4
            for r in rows
        ]
        fig, axes = plt.subplots(
            len(rows),
            1,
            figsize=(12, sum(heights)),
            sharex=True,
            squeeze=False,
            gridspec_kw={"height_ratios": heights},
        )
        # Shade the gated conditions when there is a gate; otherwise every named
        # condition, so an ungated but marked session still shows its structure.
        shade = [c for c in spans if not gate or c in gate]
        palette = ["#9ecae1", "#a1d99b", "#fdd0a2", "#dadaeb", "#c7e9c0"]
        for i, row in enumerate(rows):
            ax = axes[i, 0]
            for j, condition in enumerate(shade):
                for k, (lo, hi) in enumerate(spans[condition]):
                    ax.axvspan(
                        lo,
                        hi,
                        color=palette[j % len(palette)],
                        alpha=0.35,
                        lw=0,
                        # Named once, on the top row's legend.
                        label=condition if i == 0 and k == 0 else None,
                    )
            ax.grid(True, axis="x", alpha=0.25)
            if row == "markers":
                for r, code in enumerate(codes):
                    t_m = [float(t) - t0 for t, c in marker_list if int(c) == code]
                    ax.plot(t_m, [r] * len(t_m), "|", ms=12, mew=1.6, color="#2f6fad")
                ax.set_yticks(range(len(codes)))
                ax.set_yticklabels([f"{inverse.get(c, c)} ({c})" for c in codes], fontsize=8)
                ax.set_ylim(-0.6, len(codes) - 0.4)
                ax.set_ylabel("Markers", fontsize=8)
            elif row == "windows":
                colours = ["#7f8c8d", "#e67e22", "#c0392b"]
                for r, (name, flags) in enumerate(states.items()):
                    bars = [
                        (times[w] - hop, hop)
                        for w in np.flatnonzero(flags)
                        if w < len(times) and np.isfinite(times[w])
                    ]
                    ax.broken_barh(bars, (r - 0.35, 0.7), color=colours[r % len(colours)])
                ax.set_yticks(range(len(states)))
                ax.set_yticklabels(list(states), fontsize=8)
                ax.set_ylim(-0.6, len(states) - 0.4)
            elif row == "snr":
                ax.plot(times[: len(snr)], snr[: len(times)], lw=1.2, color="#2f6fad")
                ax.set_ylabel("SNR (dB)", fontsize=8)
                ax.grid(True, alpha=0.25)
            else:
                mod = row
                vals = np.asarray(self.nf_data.get(mod, []), dtype=float)
                t = times[: len(vals)]
                ax.plot(t, vals, lw=1.4, color="#31424e", zorder=3)
                # Rewarded windows, from the protocol's own record rather than a
                # threshold re-applied here: those can disagree for an adaptive one.
                if mod in rewarded:
                    hit = np.asarray(rewarded[mod], dtype=bool)[: len(vals)]
                else:  # reward_data set by hand: a magnitude above 0
                    hit = np.asarray(rewards.get(mod, []), dtype=float)[: len(vals)] > 0
                # Out of the windows judged, as the reward rates are.
                mask = _judged_mask(self, mod)
                n_judged = len(hit) if mask is None else int(np.sum(mask[: len(hit)]))
                if hit.size and hit.any():
                    ax.plot(
                        t[: len(hit)][hit],
                        vals[: len(hit)][hit],
                        ".",
                        ms=5,
                        color="#c0392b",
                        zorder=4,
                        label=f"rewarded ({int(hit.sum())}/{n_judged})",
                    )
                judged = np.asarray(
                    (getattr(self, "threshold_data", {}) or {}).get(mod, []), dtype=float
                )[: len(vals)]
                threshold = getattr(protocols.get(mod), "current_threshold", None)
                if judged.size and np.isfinite(judged).any():
                    # The level each window was judged against, as it moved.
                    ax.plot(
                        t[: len(judged)],
                        judged,
                        ls="--",
                        lw=1.0,
                        color="#c0392b",
                        alpha=0.7,
                        label="threshold",
                    )
                elif threshold is not None and np.isfinite(threshold):
                    # A snapshot, not a trace: an adaptive protocol moved during the
                    # run and only its final value survives.
                    ax.axhline(
                        float(threshold),
                        ls="--",
                        lw=1.0,
                        color="#c0392b",
                        alpha=0.7,
                        label="final threshold",
                    )
                # _label_for already appends the instance label.
                ylabel = _label_for(mod)
                unit = _unit_for(mod, (getattr(self, "mod_params_dict", {}) or {}).get(mod))
                ax.set_ylabel(f"{ylabel}\n{unit}" if unit else ylabel, fontsize=8)
                if mod == combined:
                    ax.set_facecolor("#fbfbfd")
                ax.grid(True, alpha=0.25)
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                seen: dict = {}
                for h, lbl in zip(handles, labels):
                    seen.setdefault(lbl, h)
                ax.legend(seen.values(), seen.keys(), fontsize=7, loc="upper right", ncol=3)
        axes[-1, 0].set_xlabel("Time from first window (s)" if measured else "Nominal time (s)")
        finite = times[np.isfinite(times)]
        if finite.size:
            # The session's span: a marker from long before it would squash the traces.
            axes[-1, 0].set_xlim(finite[0] - 2 * hop, finite[-1] + hop)
        fig.tight_layout()
        return fig, measured

    def _report_source_rows(self, modalities: list) -> list:
        """One row per source-space instance: ROIs, pairs, band, inverse method."""
        params = getattr(self, "mod_params_dict", {}) or {}
        rows = []
        for mod in modalities:
            base = split_modality(mod)[0]
            if base not in SOURCE_MODALITIES:
                continue
            entry = params.get(mod, {}) or {}
            rois = entry.get("rois")
            if isinstance(rois, (list, tuple)):
                names = []
                for roi in rois:
                    names.extend(roi.keys()) if isinstance(roi, dict) else names.append(str(roi))
                rois = ", ".join(names)
            pairs = entry.get("pairs") or ([entry["pair"]] if entry.get("pair") else None)
            frange = entry.get("frange")
            rows.append(
                (
                    mod,
                    entry.get("atlas") or getattr(self, "source_atlas", None),
                    entry.get("inverse_method") or entry.get("method"),
                    f"{frange[0]}–{frange[1]} Hz" if frange else None,
                    rois,
                    " ; ".join("↔".join(map(str, p)) for p in pairs) if pairs else None,
                )
            )
        return rows

    def create_report(
        self,
        overwrite: bool = True,
        include_psd: bool = True,
        include_nf_signal: bool = True,
        open_browser: bool = False,
        *,
        run: Optional[int] = None,
        include_markers: bool = True,
        include_quality: bool = True,
        include_source: bool = True,
        include_columns: bool = True,
        include_runs: bool = True,
    ) -> Path:
        """Generate a self-contained HTML report for the session.

        The report is organised into sections: a session summary, the
        neurofeedback traces, markers and gating, data quality, the source-space
        configuration, the baseline recording, and the column dictionary.
        Sections whose data the session does not have are omitted, so a plain
        sensor-space run produces a shorter report rather than empty panels.

        The summary is rendered from the same ``meta`` block :meth:`save` writes
        into the JSON, so the two cannot disagree.

        Parameters
        ----------
        overwrite : bool, default True
            Overwrite an existing report file with the same name.
        include_psd : bool, default True
            Add a baseline power-spectral-density plot (1–40 Hz).
        include_nf_signal : bool, default True
            Add the session timeline: markers, windows withheld, rejected or over
            the artifact limit, each feature with its rewarded windows, and SNR,
            on one time axis with the conditions shaded.
        open_browser : bool, default False
            Open the saved report in the default web browser.
        run : int | None
            BIDS ``run-`` entity.  Defaults to the run :meth:`record_main`
            recorded, so the blocks of a :meth:`run_blocks` session each get
            their own report instead of overwriting one another.
        include_markers : bool, default True
            Add the gating summary and the timeline's markers, if a marker stream
            was attached.
        include_quality : bool, default True
            Add artifact rate, dropped windows, the latency summary, and the
            timeline's SNR.
        include_source : bool, default True
            Add the ROIs, atlas and inverse method of each source-space
            modality.
        include_columns : bool, default True
            Add the data dictionary describing every saved column.
        include_runs : bool, default True
            When the subject has earlier neurofeedback runs saved, add the runs
            so far: each run's reward rate and regulation effect (task minus
            rest, as Cohen's d), with its slope over the runs, as
            :class:`~mne_rt.viz.RunComparison` computes them. Runs without
            rewards (transfer runs) are marked and left out of the slope.

            .. versionadded:: 1.4.0

        Returns
        -------
        report_path : pathlib.Path
            Full path of the saved HTML report file.

        Raises
        ------
        RuntimeError
            If :meth:`record_baseline` has not been called yet.

        Examples
        --------
        ::

            nf.record_main(duration=300, modality="sensor_power", run=1)
            path = nf.create_report(open_browser=True)
        """
        if getattr(self, "raw_baseline", None) is None:
            raise RuntimeError(
                "create_report() needs a baseline recording. Call record_baseline() first."
            )
        self._ensure_dirs()

        # Prefer the parsed specs so the report can never disagree with what
        # the loop actually ran; fall back for a report built without one.
        modalities = [s.name for s in getattr(self, "_mod_specs", []) or []] or [
            m for m in (getattr(self, "nf_data", {}) or {})
        ]
        combined = getattr(self, "_combined_name", None)
        if (
            combined
            and combined in (getattr(self, "nf_data", {}) or {})
            and combined not in modalities
        ):
            # The trace the subject actually saw when a combiner is used; it is
            # not in `_mod_specs`, and leaving it out omits the feedback itself.
            modalities = modalities + [combined]
        meta = self._session_meta()
        title = f"Neurofeedback — sub-{self.subject_id} ses-{self.session}"
        report = Report(title=title, image_format="png")

        # Session summary
        gate = meta["gate_conditions"]
        n_total = int(getattr(self, "n_total_windows", 0))
        # `n_gated_windows` counts the windows gated *out* (feedback withheld): named
        # once, here, so the split is not inverted.
        n_withheld = int(meta["n_gated_windows"])
        n_delivered = max(0, n_total - n_withheld) if n_total else 0
        summary = [
            ("Subject", f"sub-{meta['subject_id']}"),
            ("Session", f"ses-{meta['session']}"),
            ("Data type", meta["data_type"]),
            ("Modalities", ", ".join(meta["modalities"]) or "—"),
            ("Sampling rate", f"{meta['sfreq_hz']:.1f} Hz" if meta["sfreq_hz"] else "—"),
            (
                "Window / hop",
                f"{meta['winsize_s']:.2f} s / {meta['hop_s']:.2f} s" if meta["winsize_s"] else "—",
            ),
            ("Duration", f"{meta['duration_s']:.1f} s" if meta["duration_s"] else "—"),
            ("Windows analysed", n_total or "—"),
            ("Windows dropped (short)", meta["n_short_windows"]),
            ("Artifact correction", meta["artifact_correction"]),
            (
                "Artifact rate",
                f"{meta['artifact_rate']:.1%}" if meta["artifact_rate"] is not None else "—",
            ),
            ("Z-score normalised", "yes" if meta["zscore_normalize"] else "no"),
            ("Gate conditions", ", ".join(gate) if gate else "none (ungated)"),
            ("Windows with feedback", f"{n_delivered} of {n_total}" if gate and n_total else "—"),
            ("Windows withheld", n_withheld if gate else "—"),
            ("Started", meta["start_time"] or "—"),
            ("Ended", meta["end_time"]),
        ]
        report.add_html(
            self._html_table(summary), title="Session summary", section="Summary", tags=("summary",)
        )

        # Neurofeedback traces
        shown = modalities if include_nf_signal and (getattr(self, "nf_data", None) or None) else []
        fig_nf, measured = self._report_timeline_figure(
            shown, markers=include_markers, quality=include_quality
        )
        if fig_nf is not None:
            caption = (
                "Markers, window states, features with their rewards, and SNR on one "
                "time axis, from the recorded window onsets; each window is drawn at its "
                "end, when its feature was computed."
                if measured
                else "No window onsets were recorded, so the time axis is the nominal "
                "index × hop grid and drifts from real time; markers are left out."
            )
            if gate:
                caption += f" Shaded spans are the gated condition(s): {', '.join(gate)}."
            report.add_figure(
                fig=fig_nf,
                title="Session timeline",
                caption=caption,
                section="Neurofeedback",
                tags=("neurofeedback",),
            )
            plt.close(fig_nf)

        if include_runs:
            self._report_runs(report, modalities)

        # Markers and gating
        if include_markers and (getattr(self, "markers", None) or meta["gate_conditions"]):
            notes = []
            if gate and n_total and n_delivered == 0:
                notes.append(
                    self._report_note(
                        f"<b>No feedback was delivered.</b> Every one of the {n_total} "
                        f"windows fell outside <code>gate_conditions={html.escape(str(gate))}</code>. Check "
                        "that the paradigm publishes the expected codes, and that both "
                        "streams are clock-synchronised if they come from different hosts.",
                        level="bad",
                    )
                )
            elif gate and n_total and n_withheld == 0:
                notes.append(
                    self._report_note(
                        "Every window was inside the gate, so gating never suppressed "
                        "feedback. That is expected only if the task ran continuously.",
                        level="warn",
                    )
                )
            counts: dict = {}
            for condition in getattr(self, "window_conditions", []) or []:
                counts[str(condition)] = counts.get(str(condition), 0) + 1
            rows = [
                (
                    name,
                    meta["marker_id"].get(name, "—"),
                    n,
                    f"{n / max(1, sum(counts.values())):.1%}",
                    "yes" if (not gate or name in gate) else "no",
                )
                for name, n in sorted(counts.items(), key=lambda kv: -kv[1])
            ]
            body = "".join(notes)
            if rows:
                body += self._html_table(
                    rows, header=("Condition", "Code", "Windows", "Share", "In gate")
                )
            body += self._html_table(
                [
                    ("Markers received", len(getattr(self, "markers", []) or [])),
                    ("Marker codes", ", ".join(f"{k}={v}" for k, v in meta["marker_id"].items())),
                    ("Windows with feedback", f"{n_delivered} of {n_total or '?'}"),
                    ("Windows withheld by the gate", n_withheld),
                ]
            )
            report.add_html(body, title="Gating", section="Markers", tags=("markers",))

        # Data quality
        if include_quality:
            rows = [
                ("Windows analysed", n_total or "—"),
                (
                    "Artifact-flagged windows",
                    f"{getattr(self, 'n_artifact_windows', 0)}"
                    + (f" ({meta['artifact_rate']:.1%})" if meta["artifact_rate"] else ""),
                ),
                ("Windows dropped (short)", meta["n_short_windows"]),
            ]
            notes = []
            if meta["n_short_windows"]:
                notes.append(
                    self._report_note(
                        f"{meta['n_short_windows']} window(s) were discarded for arriving "
                        "short. A non-integral <code>winsize × sfreq</code> drops every "
                        "window; a few scattered drops are normal.",
                        level="warn" if n_total else "bad",
                    )
                )
            hop_ms = meta["hop_s"] * 1e3
            for key, label in (
                ("sample_to_read", "Latency — sample to read"),
                ("sample_to_output", "Latency — sample to output"),
            ):
                vals = (getattr(self, "latencies", None) or {}).get(key) or []
                if vals:
                    arr = np.asarray(vals, dtype=float) * 1e3
                    rows.append(
                        (
                            label,
                            f"median {np.median(arr):.1f} ms, p95 {np.percentile(arr, 95):.1f} ms",
                        )
                    )
            delays = getattr(self, "method_delays", {}) or {}
            for name, vals in delays.items():
                if not vals:
                    continue
                arr = np.asarray(vals, dtype=float) * 1e3
                rows.append(
                    (
                        f"Latency — {name}",
                        f"mean {arr.mean():.1f} ms, p95 {np.percentile(arr, 95):.1f} ms",
                    )
                )
            if delays and hop_ms:
                # p95 of the summed per-window cost: summing each method's p95 assumes they
                # peak together.
                traces = [np.asarray(v, dtype=float) for v in delays.values() if v]
                width = min(len(t) for t in traces)
                total_p95 = float(
                    np.percentile(np.sum([t[:width] for t in traces], axis=0) * 1e3, 95)
                )
                rows.append(("Latency — total p95", f"{total_p95:.1f} ms of a {hop_ms:.0f} ms hop"))
                if total_p95 > hop_ms:
                    notes.append(
                        self._report_note(
                            f"Feature computation (p95 {total_p95:.0f} ms) exceeds the "
                            f"{hop_ms:.0f} ms hop, so the loop cannot keep up and feedback "
                            "lags behind the subject.",
                            level="bad",
                        )
                    )
            report.add_html(
                "".join(notes) + self._html_table(rows),
                title="Data quality",
                section="Quality",
                tags=("quality",),
            )

        # Source space
        # Tables, not renderings: a 3-D view needs the optional pyvista.
        if include_source:
            rows = self._report_source_rows(modalities)
            if rows:
                report.add_html(
                    self._html_table(
                        rows,
                        header=("Modality", "Atlas", "Inverse", "Band", "ROIs", "Pairs"),
                    ),
                    title="Source-space configuration",
                    section="Source space",
                    tags=("source",),
                )

        # Baseline
        report.add_raw(
            self.raw_baseline,
            title="Baseline recording",
            psd=False,
            butterfly=False,
            tags=("baseline",),
        )
        if include_psd:
            spectrum = self.raw_baseline.compute_psd(fmax=40.0)
            # One axes per channel type in the spectrum (compute_psd drops ECG, EMG,
            # misc and bads), or the plot refuses the axes list.
            n_axes = max(1, len(set(spectrum.info.get_channel_types(unique=True))))
            # constrained_layout, not tight_layout: MNE's PSD plot adds an inset
            # axes that tight_layout cannot place, and warns about it every time.
            fig_psd, ax_psd = plt.subplots(
                n_axes, 1, figsize=(10, 4 * n_axes), layout="constrained"
            )
            axes = list(np.atleast_1d(ax_psd))
            spectrum.plot(axes=axes, show=False)
            # On the figure: MNE titles each panel with its channel type.
            fig_psd.suptitle("Baseline PSD (up to 40 Hz)")
            report.add_figure(
                fig=fig_psd, title="Baseline PSD", section="Baseline", tags=("baseline",)
            )
            plt.close(fig_psd)

        # Column dictionary
        if include_columns and (getattr(self, "nf_data", None) or None):
            columns = describe_nf_columns(
                nf_data=self.nf_data,
                # Without `windows`, the six columns a reader most needs are absent; save()
                # describes them in the same sidecar.
                windows=self._session_windows(),
                reward=getattr(self, "reward_data", {}) or {},
                snr=getattr(self, "snr_data", []) or [],
                meta=meta,
                threshold=getattr(self, "threshold_data", {}) or {},
                rewarded=_matching_verdicts(self),
            )
            # The sidecar also carries scalar session metadata (sfreq_hz and
            # friends) beside the per-column dicts; only the dicts are columns.
            rows = [
                (
                    name,
                    entry.get("LongName", ""),
                    entry.get("Units", ""),
                    entry.get("Description", ""),
                )
                for name, entry in columns.items()
                if isinstance(entry, dict)
            ]
            report.add_html(
                self._html_table(rows, header=("Column", "Long name", "Units", "Description")),
                title="Saved columns",
                section="Data dictionary",
                tags=("columns",),
            )

        # BIDS order puts `run-` after `task-`, and the stem record_main built
        # already has it — without one, block 2 overwrites block 1's report.
        if run is not None:
            # Zero-padded, matching the stem record_main builds, so a report
            # asked for by number sits beside the beh files of the same run.
            stem = _build_bids_stem(
                self.subject_id, self.session, "neurofeedback", f"{int(run):02d}"
            )
            # run_blocks rebinds nf_data per block, so only the last run is held:
            # refuse another name rather than save it under the wrong file.
            current = getattr(self, "_session_stem", None)
            if current is not None and current != stem:
                raise ValueError(
                    f"run={run} does not match the run this session last recorded "
                    f"({current!r}). The stream holds only the most recent run's data, so "
                    "a report for an earlier one would carry the wrong traces. Call "
                    "create_report() with no run= for the run just recorded."
                )
        else:
            stem = getattr(
                self,
                "_session_stem",
                _build_bids_stem(self.subject_id, self.session, "neurofeedback", None),
            )
        report_path = self.subject_dir / "reports" / f"{stem}_report.html"
        report.save(report_path, overwrite=overwrite, open_browser=open_browser)
        return report_path
