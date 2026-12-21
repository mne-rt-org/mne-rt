"""Several runs of a session side by side, on one time axis."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pyqtgraph as pg
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QMainWindow,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mne_rt._logging import logger, set_log_level
from mne_rt.viz import _panel, _theme
from mne_rt.viz._labels import _label_for
from mne_rt.viz._layout import fit_to_screen
from mne_rt.viz.nf_plot import _COLORS
from mne_rt.viz.session_replay import (
    _STRIP_PX,
    SessionReplay,
    _condition_bars,
    _judged,
    _paused_spans,
    _reward_spans,
    _threshold_steps,
    _window_at,
)

_ALL = "all windows"
_REFERENCES = {"recorded": "As recorded", "baseline": "Change from baseline (SD)"}
_METRICS = {"effect": "Regulation effect (d)", "reward": "Reward rate (%)", "task": "Task mean"}
_BLOCK_PX = 260  # the block-average column's width
_LAYOUTS = {"stacked": "Stacked", "overlay": "Overlay"}
_TABLE_SEP = {".csv": ",", ".tsv": "\t"}


def _run_label(path: Optional[Path], k: int) -> str:
    """``run 2`` from ``..._run-02_beh.json``; else the file's stem, or ``#k``."""
    if path is None:
        return f"#{k + 1}"
    found = re.search(r"_run-(\d+)", path.name)
    if found:
        return f"run {int(found.group(1))}"
    return path.name[: -len("_beh.json")] if path.name.endswith("_beh.json") else path.stem


def _unique_labels(runs) -> None:
    """``run 1`` twice (two sessions' first runs) becomes their file names."""
    names = [r.label for r in runs]
    for r in runs:
        if names.count(r.label) > 1 and r._path is not None:
            r.label = (
                r._path.name[: -len("_beh.json")]
                if r._path.name.endswith("_beh.json")
                else r._path.stem
            )
    seen: dict[str, int] = {}
    for r in runs:  # the same file twice: numbered
        seen[r.label] = seen.get(r.label, 0) + 1
        if seen[r.label] > 1 or [x.label for x in runs].count(r.label) > 1:
            r.label = f"{r.label} ({seen[r.label]})"


def _blocks(conds) -> list[tuple[str, int, int]]:
    """Each run of windows with one condition: ``(condition, first, stop)``."""
    out: list[tuple[str, int, int]] = []
    for k, c in enumerate(conds):
        if c is None:
            continue
        if out and out[-1][0] == c and out[-1][2] == k:
            out[-1] = (c, out[-1][1], k + 1)
        else:
            out.append((c, k, k + 1))
    return out


def _cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    """``(mean(a) - mean(b))`` over their pooled SD; NaN under two values each."""
    if a.size < 2 or b.size < 2:
        return np.nan
    pooled = np.sqrt(
        ((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2)
    )
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else np.nan


def _baseline_of(run, m: str) -> tuple[Optional[tuple[float, float]], str]:
    """``((mean, sd), "")`` of ``m`` on the run's baseline, or ``(None, why)``."""
    meta = run._meta
    if "baseline_reference" not in meta:
        return None, "saved before MNE-RT 1.4"
    ref = meta.get("baseline_reference")
    if ref is None:
        return None, meta.get("baseline_reference_note") or "no baseline reference"
    entry = ref.get(m)
    if not entry or not entry.get("sd"):
        return None, f"no baseline value for {_label_for(m)}"
    return (float(entry["mean"]), float(entry["sd"])), ""


def _slope(y: np.ndarray, keep: np.ndarray) -> tuple[float, float]:
    """The least-squares line ``(slope, intercept)`` over the runs kept, by run order."""
    x = np.arange(y.size, dtype=float)
    ok = keep & np.isfinite(y)
    if ok.sum() < 2:
        return np.nan, np.nan
    slope, intercept = np.polyfit(x[ok], y[ok], 1)
    return float(slope), float(intercept)


class RunComparison(QMainWindow):
    """Several saved runs of a session, stacked on one time axis.

    Each run is a row: the chosen feature over the run's time, with the
    threshold each window was judged against, the rewarded windows and the
    conditions below it. The rows share the time axis (seconds from each run's
    start) and the feature's scale, and one cursor runs through all of them.
    When the runs have conditions, each row's block average is beside it:
    the feature over each condition's blocks, aligned to the block's start,
    with its spread. Beside them, the reward rate of each run, over all its
    judged windows and in each condition, and the regulation effect (task
    minus rest, as Cohen's d) over the runs, with its slope.

    The runs can also be drawn over one another on one plot (``layout``),
    each in its own shade, later runs brighter; the block average beside it
    is then the task condition's, one curve per run. Each run's time can
    start at its first block of a condition (``align``) instead of its start.

    A click moves the cursor, the wheel zooms in time, and a double click on
    a run opens it in :class:`~mne_rt.viz.SessionReplay` at the cursor (in
    the overlay, the run whose value is nearest the click).

    Parameters
    ----------
    fnames : list of (path-like | dict)
        At least two sessions saved by :meth:`~mne_rt.RTStream.record_main`
        (their ``beh/<stem>_beh.json``), or their contents, in the order to
        compare them.
    labels : list of str | None
        Each run's name; ``None`` for ``run <n>`` from the file names.
    modality : str | None
        The feature shown; ``None`` for the first one the runs share.
    task, rest : str | None
        The conditions the regulation effect compares; ``None`` for a
        condition named like ``rest`` and the first other one.
    transfer : list of (str | int) | None
        The transfer runs (no feedback), by label or position: marked, and left
        out of the learning curve's slope.
    reference : ``"recorded"`` | ``"baseline"``
        The values as recorded, or as each run's change from its baseline in
        the baseline's SDs, so runs on different days compare. The baseline's
        values are saved by sessions from MNE-RT 1.4 without z-scoring or
        artifact correction.
    layout : ``"stacked"`` | ``"overlay"``
        A row per run, or every run on one plot (without the thresholds,
        rewards and conditions, which the stacked rows show).
    align : str | None
        A condition: each run's time is then counted from the start of its
        first block of it, so the runs' blocks line up. ``None`` counts from
        each run's start. A run without the condition keeps its start.
    verbose : bool | str | int | None
        Control verbosity of the logging output.

    See Also
    --------
    mne_rt.viz.SessionReplay : One session, with its raw signal and notes.
    RunComparison.from_subject : Every run a subject has saved.

    Notes
    -----
    .. versionadded:: 1.4.0
    """

    def __init__(
        self,
        fnames,
        *,
        labels: Optional[list[str]] = None,
        modality: Optional[str] = None,
        task: Optional[str] = None,
        rest: Optional[str] = None,
        transfer=None,
        reference: str = "recorded",
        layout: str = "stacked",
        align: Optional[str] = None,
        verbose=None,
    ) -> None:
        set_log_level(verbose)
        fnames = [fnames] if isinstance(fnames, (str, Path, dict)) else list(fnames)
        if len(fnames) < 2:
            raise ValueError(
                f"RunComparison compares at least two runs, got {len(fnames)}; "
                "SessionReplay replays one."
            )
        if labels is not None and len(labels) != len(fnames):
            raise ValueError(f"{len(labels)} labels for {len(fnames)} runs.")
        if labels is not None and len(set(map(str, labels))) != len(labels):
            raise ValueError(f"Each run needs its own label, got {list(labels)}.")
        runs = []
        for k, f in enumerate(fnames):
            path: Optional[Path] = None
            if isinstance(f, dict):
                payload = f
            else:
                path = Path(f)
                payload = json.loads(path.read_text())
            ns = SimpleNamespace()
            try:
                SessionReplay._load_session(ns, payload)
            except ValueError as err:
                raise ValueError(f"{path.name if path else f'Run {k + 1}'}: {err}") from None
            ns._path = path
            ns.label = str(labels[k]) if labels is not None else _run_label(path, k)
            runs.append(ns)
        if labels is None:
            _unique_labels(runs)
        mods = list(dict.fromkeys(m for r in runs for m in r._mods))
        shared = [m for m in mods if all(m in r._mods for r in runs)]
        modality = modality if modality is not None else (shared or mods)[0]
        if modality not in mods:
            raise ValueError(f"No run has the modality {modality!r}; they have {mods}.")
        super().__init__()
        self._runs = runs
        self._mods = mods
        self._modality = modality
        names = [c for r in runs for c in r._conditions if c is not None]
        conds = list(dict.fromkeys(names))
        self._cond_colors = {c: _theme.SERIES[k % len(_theme.SERIES)] for k, c in enumerate(conds)}
        for name, c in (("task", task), ("rest", rest)):
            if c is not None and c not in conds:
                raise ValueError(f"No run has the condition {c!r} ({name}); they have {conds}.")
        if rest is None:
            rest = next((c for c in conds if "rest" in str(c).lower() and c != task), None)
        if task is None:
            task = next((c for c in conds if c != rest), None)
        self._task, self._rest = task, rest
        self._transfer = np.zeros(len(runs), dtype=bool)
        for t in (
            []
            if transfer is None
            else ([transfer] if isinstance(transfer, (str, int)) else transfer)
        ):
            k = (
                t
                if isinstance(t, (int, np.integer))
                else next((i for i, r in enumerate(runs) if r.label == t), None)
            )
            if k is None or not 0 <= k < len(runs):
                raise ValueError(
                    f"No run {t!r} to mark as transfer; the runs are {[r.label for r in runs]}."
                )
            self._transfer[k] = True
        if reference not in _REFERENCES:
            raise ValueError(f"reference must be one of {list(_REFERENCES)}, got {reference!r}.")
        self._reference = reference
        if layout not in _LAYOUTS:
            raise ValueError(f"layout must be one of {list(_LAYOUTS)}, got {layout!r}.")
        self._layout = layout
        if align is not None and align not in conds:
            raise ValueError(f"No run has the condition {align!r} to align on; they have {conds}.")
        self._align = align
        # Later runs brighter: their order is what the shades tell.
        base = np.array(pg.mkColor(_theme.FG).getRgb()[:3], dtype=float)
        bg = np.array(pg.mkColor(_theme.BG).getRgb()[:3], dtype=float)
        self._run_colors = [
            pg.mkColor(*(bg + f * (base - bg)).astype(int))
            for f in np.linspace(0.35, 1.0, len(runs))
        ]
        self._metric = "effect"
        self._t_min = min(r._t_min for r in runs)
        self._t_max = max(r._t_max for r in runs)
        self._t = self._t_min
        self._replays: list[SessionReplay] = []
        self._build_ui()
        self.setWindowTitle(f"MNE-RT — Runs compared ({len(runs)})")
        fit_to_screen(self, 1400, 860)
        self._draw()

    @classmethod
    def from_subject(cls, path, *, bids_task: Optional[str] = None, **kwargs) -> RunComparison:
        """Every run a subject has saved, in the order they were recorded.

        Parameters
        ----------
        path : path-like
            The subject's folder (``sub-01``), or one of its sessions'. The
            runs are the sessions :meth:`~mne_rt.RTStream.record_main` saved
            under it (``beh/<stem>_beh.json``); ``derivatives`` and
            ``sourcedata`` are not looked in.
        bids_task : str | None
            The BIDS task whose runs to compare; ``None`` when they have one.
            (``task`` in ``kwargs`` is the condition, as in
            :class:`RunComparison`.)
        **kwargs
            Passed to :class:`RunComparison`. A transfer run can also be
            given by its file.

        Returns
        -------
        comparison : RunComparison
            The runs in the order of their saved start times (for files saved
            without one, by session, then run, numbers in numerical order),
            each labelled ``run 2``, or ``ses-01 run 2`` when there are
            several sessions.
        """
        path = Path(path)
        if not path.is_dir():
            raise ValueError(f"{path} is not a folder.")
        found = []
        for f in sorted(path.rglob("*_beh.json")):
            if {"derivatives", "sourcedata"} & set(f.relative_to(path).parts):
                continue
            try:
                payload = json.loads(f.read_text())
            except (OSError, ValueError):
                payload = None
            # A BIDS export's column sidecar shares the name: not a session.
            if not isinstance(payload, dict) or not {"meta", "data"} <= set(payload):
                logger.debug("%s is not a saved session; left out.", f)
                continue
            found.append((f, payload["meta"].get("start_time")))

        def entity(f: Path, key: str) -> Optional[str]:
            m = re.search(rf"(?:^|_){key}-([^_]+)", f.name)
            return m.group(1) if m else None

        subjects = sorted({s for f, _ in found if (s := entity(f, "sub")) is not None})
        if len(subjects) > 1:
            raise ValueError(
                f"{path} has runs of several subjects, {subjects}: give one subject's folder."
            )
        tasks = sorted({t for f, _ in found if (t := entity(f, "task")) is not None})
        if bids_task is not None:
            found = [(f, t) for f, t in found if entity(f, "task") == bids_task]
        elif len(tasks) > 1:
            raise ValueError(
                f"{path} has runs of several tasks, {tasks}: pick one with bids_task=."
            )
        if len(found) < 2:
            raise ValueError(
                f"RunComparison needs at least two runs; found {len(found)} under {path}"
                + (f" for task {bids_task!r}." if bids_task is not None else ".")
            )

        def natural(text: Optional[str]):
            return [
                (0, int(x), "") if x.isdigit() else (1, 0, x)
                for x in re.split(r"(\d+)", text or "")
            ]

        def by_name(item):
            f = item[0]
            return (natural(entity(f, "ses")), natural(entity(f, "run")), f.name)

        if all(t for _, t in found):
            found.sort(key=lambda item: (item[1], by_name(item)))
        else:
            found.sort(key=by_name)
        files = [f for f, _ in found]
        if "labels" not in kwargs:
            sessions = {entity(f, "ses") for f in files}
            labels = []
            for k, f in enumerate(files):
                ses, run = entity(f, "ses"), _run_label(f, k)
                labels.append(f"ses-{ses} {run}" if ses and len(sessions) > 1 else run)
            if len(set(labels)) == len(labels):
                kwargs["labels"] = labels
        transfer = kwargs.get("transfer")
        if transfer is not None:
            given = [transfer] if isinstance(transfer, (str, int, Path)) else list(transfer)
            where = {f.resolve(): k for k, f in enumerate(files)}
            # A file is its position; a label stays a label.
            kwargs["transfer"] = [
                where.get(Path(t).resolve(), str(t)) if isinstance(t, (str, Path)) else t
                for t in given
            ]
        return cls(files, **kwargs)

    # What is compared

    @property
    def labels(self) -> list[str]:
        """The runs' names, in order."""
        return [r.label for r in self._runs]

    @property
    def modality(self) -> str:
        """The feature shown."""
        return self._modality

    def set_modality(self, modality: str) -> None:
        """Show ``modality`` in every run that has it."""
        if modality not in self._mods:
            raise ValueError(f"No run has the modality {modality!r}; they have {self._mods}.")
        self._modality = modality
        self._mod_box.blockSignals(True)
        self._mod_box.setCurrentIndex(self._mods.index(modality))
        self._mod_box.blockSignals(False)
        self._draw()

    @property
    def task(self) -> Optional[str]:
        """The condition regulated in, for the regulation effect."""
        return self._task

    @property
    def rest(self) -> Optional[str]:
        """The condition the regulation effect compares with."""
        return self._rest

    def set_conditions(self, task: Optional[str], rest: Optional[str]) -> None:
        """Compare ``task`` with ``rest`` in the regulation effect."""
        for c in (task, rest):
            if c is not None and c not in self._cond_colors:
                raise ValueError(
                    f"No run has the condition {c!r}; they have {list(self._cond_colors)}."
                )
        self._task, self._rest = task, rest
        for box, c in ((self._task_box, task), (self._rest_box, rest)):
            box.blockSignals(True)
            box.setCurrentIndex(self._box_conds.index(c))
            box.blockSignals(False)
        if self._layout == "overlay":  # its block average is the task's
            self._draw()
        else:
            self._draw_effect()

    @property
    def transfer(self) -> list[str]:
        """The transfer runs' labels."""
        return [r.label for r, t in zip(self._runs, self._transfer) if t]

    @property
    def reference(self) -> str:
        """``"recorded"``, or ``"baseline"`` for the change from each run's baseline."""
        return self._reference

    def set_reference(self, reference: str) -> None:
        """Show the values as recorded, or as the change from each run's baseline."""
        if reference not in _REFERENCES:
            raise ValueError(f"reference must be one of {list(_REFERENCES)}, got {reference!r}.")
        self._reference = reference
        self._ref_box.blockSignals(True)
        self._ref_box.setCurrentIndex(list(_REFERENCES).index(reference))
        self._ref_box.blockSignals(False)
        self._draw()

    @property
    def layout(self) -> str:
        """``"stacked"`` (a row per run) or ``"overlay"`` (the runs on one plot)."""
        return self._layout

    def set_layout(self, layout: str) -> None:
        """Draw a row per run (``"stacked"``) or every run on one plot (``"overlay"``)."""
        if layout not in _LAYOUTS:
            raise ValueError(f"layout must be one of {list(_LAYOUTS)}, got {layout!r}.")
        self._layout = layout
        self._layout_box.blockSignals(True)
        self._layout_box.setCurrentIndex(list(_LAYOUTS).index(layout))
        self._layout_box.blockSignals(False)
        self._draw()

    @property
    def align(self) -> Optional[str]:
        """The condition whose first block each run's time counts from, or ``None``."""
        return self._align

    def set_align(self, condition: Optional[str]) -> None:
        """Count each run's time from its first block of ``condition`` (``None``: its start)."""
        if condition is not None and condition not in self._cond_colors:
            raise ValueError(
                f"No run has the condition {condition!r}; they have {list(self._cond_colors)}."
            )
        self._align = condition
        self._align_box.blockSignals(True)
        self._align_box.setCurrentIndex(self._box_conds.index(condition))
        self._align_box.blockSignals(False)
        self._draw()

    def offsets(self) -> dict[str, Optional[float]]:
        """Each run's time origin, in seconds from its start: its first block of
        the aligned condition, ``0.0`` unaligned, ``None`` for a run without it."""
        return {r.label: self._offset(r) for r in self._runs}

    def _offset(self, run) -> Optional[float]:
        if self._align is None:
            return 0.0
        k = next((i for i, c in enumerate(run._conditions) if c == self._align), None)
        return None if k is None else float(run._slot_t0[k])

    def baseline_notes(self, modality: Optional[str] = None) -> dict[str, str]:
        """Why a run has no baseline reference for the feature (empty: it has one)."""
        m = self._modality if modality is None else modality
        return {r.label: _baseline_of(r, m)[1] for r in self._runs}

    def _view_of(self, run, m: str):
        """The run with its values (and thresholds) in the reference's units,
        and its times from its aligned block."""
        off = self._offset(run) or 0.0
        if self._reference == "recorded" and off == 0.0:
            return run
        view = SimpleNamespace(**vars(run))
        if self._reference == "baseline":
            ref, _ = _baseline_of(run, m)
            mu, sd = ref if ref is not None else (np.nan, np.nan)
            view._values = {**run._values}
            view._thresholds = {**run._thresholds}
            for d in (view._values, view._thresholds):
                if m in d:
                    d[m] = (np.asarray(d[m], dtype=float) - mu) / sd
        if off:
            for name in ("_win_t0", "_win_t1", "_slot_t0"):
                setattr(view, name, getattr(run, name) - off)
            view._t_min, view._t_max = run._t_min - off, run._t_max - off
        return view

    def _index(self, run) -> int:
        if isinstance(run, (int, np.integer)):
            if not 0 <= run < len(self._runs):
                raise IndexError(f"No run {run}; there are {len(self._runs)}.")
            return int(run)
        labels = self.labels
        if run not in labels:
            raise ValueError(f"No run {run!r}; the runs are {labels}.")
        return labels.index(run)

    def _usable(self, view, m: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The run's values, conditions and the windows that count: a value, not paused."""
        v = np.asarray(view._values.get(m, np.full(view._win_t0.size, np.nan)), dtype=float)
        n = v.size
        conds = np.array(
            list(view._conditions[:n]) + [None] * (n - len(view._conditions)), dtype=object
        )
        paused = view._paused[:n] if view._paused.size >= n else np.zeros(n, dtype=bool)
        return v, conds, np.isfinite(v) & ~paused

    def block_average(self, run, condition: str, modality: Optional[str] = None):
        """A run's feature over its blocks of ``condition``, aligned to each block's start.

        Parameters
        ----------
        run : str | int
            The run, by label or position.
        condition : str
            The condition whose blocks are averaged.
        modality : str | None
            The feature; ``None`` for the one shown.

        Returns
        -------
        times : ndarray
            Each window's end, in seconds from its block's first window's start.
        mean, sd : ndarray
            Across the blocks, in the reference's units; ``sd`` is NaN where
            fewer than two blocks reach.
        n_blocks : ndarray of int
            How many blocks have a value there (paused and rejected windows do not).
        """
        m = self._modality if modality is None else modality
        view = self._view_of(self._runs[self._index(run)], m)
        v, conds, ok = self._usable(view, m)
        blocks = [(a, b) for c, a, b in _blocks(conds) if c == condition]
        if not blocks:
            empty = np.zeros(0)
            return empty, empty, empty, np.zeros(0, dtype=int)
        longest = max(blocks, key=lambda ab: ab[1] - ab[0])
        grid = np.full((len(blocks), longest[1] - longest[0]), np.nan)
        for row, (a, b) in enumerate(blocks):
            grid[row, : b - a] = np.where(ok[a:b], v[a:b], np.nan)
        a = longest[0]
        times = view._win_t1[a : longest[1]] - view._win_t0[a]
        count = np.isfinite(grid).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(count > 0, np.nansum(grid, axis=0) / np.maximum(count, 1), np.nan)
            dev = np.where(np.isfinite(grid), grid - mean, 0.0)
            sd = np.where(
                count > 1, np.sqrt((dev**2).sum(axis=0) / np.maximum(count - 1, 1)), np.nan
            )
        return times, mean, sd, count

    def effects(self, modality: Optional[str] = None) -> dict[str, dict]:
        """Each run's regulation effect: its task windows against its rest windows.

        Parameters
        ----------
        modality : str | None
            The feature; ``None`` for the one shown.

        Returns
        -------
        effects : dict
            ``{label: {"task", "rest", "d", "n_task", "n_rest", "transfer"}}``:
            the mean of each condition's windows (in the reference's units),
            Cohen's d of task against rest, the windows each had, and whether the
            run is a transfer run. The windows overlap and follow each other, so
            d describes the run; it is no test.
        """
        m = self._modality if modality is None else modality
        out = {}
        for k, run in enumerate(self._runs):
            v, conds, ok = self._usable(self._view_of(run, m), m)
            a = v[ok & (conds == self._task)] if self._task is not None else np.zeros(0)
            b = v[ok & (conds == self._rest)] if self._rest is not None else np.zeros(0)
            out[run.label] = {
                "task": float(a.mean()) if a.size else np.nan,
                "rest": float(b.mean()) if b.size else np.nan,
                "d": _cohen_d(a, b),
                "n_task": int(a.size),
                "n_rest": int(b.size),
                "transfer": bool(self._transfer[k]),
            }
        return out

    def learning_curve(self, metric: str = "effect", modality: Optional[str] = None):
        """One value per run, and its slope over the feedback runs.

        Parameters
        ----------
        metric : ``"effect"`` | ``"reward"`` | ``"task"``
            The regulation effect (Cohen's d), the reward rate (%), or the task
            windows' mean in the reference's units.
        modality : str | None
            The feature; ``None`` for the one shown.

        Returns
        -------
        values : ndarray
            Each run's, in order; NaN where it has none.
        slope : float
            Change per run, by least squares over the runs that are not
            transfer runs; NaN with fewer than two.
        """
        if metric not in _METRICS:
            raise ValueError(f"metric must be one of {list(_METRICS)}, got {metric!r}.")
        m = self._modality if modality is None else modality
        if metric == "reward":
            rates = self.reward_rates(m)
            y = np.array([100.0 * rates[r.label][_ALL] for r in self._runs])
        else:
            eff = self.effects(m)
            y = np.array([eff[r.label]["d" if metric == "effect" else "task"] for r in self._runs])
        return y, _slope(y, ~self._transfer)[0]

    def reward_rates(self, modality: Optional[str] = None) -> dict[str, dict[str, float]]:
        """Each run's reward rate, over its judged windows and in each condition.

        Parameters
        ----------
        modality : str | None
            The feature; ``None`` for the one shown.

        Returns
        -------
        rates : dict
            ``{label: {"all windows": rate, condition: rate, ...}}``, each from
            0 to 1 over the windows its protocol judged; NaN where a run has
            none (no protocol for the modality, or the condition not in it).
        """
        m = self._modality if modality is None else modality
        out = {}
        for run in self._runs:
            judged = _judged(run, m)
            rewarded = run._rewarded.get(m, np.zeros(judged.size, dtype=bool))
            conds = np.array(
                run._conditions[: judged.size] + [None] * (judged.size - len(run._conditions)),
                dtype=object,
            )
            rates = {_ALL: float(rewarded[judged].mean()) if judged.any() else np.nan}
            for cond in self._cond_colors:
                mask = judged & (conds == cond)
                rates[cond] = float(rewarded[mask].mean()) if mask.any() else np.nan
            out[run.label] = rates
        return out

    # Navigation

    @property
    def time(self) -> float:
        """The cursor's time, in seconds from each run's start."""
        return self._t

    def seek(self, t: float) -> None:
        """Move the cursor to ``t`` seconds in every run."""
        self._t = float(np.clip(t, self._t_min, self._t_max))
        for line in self._cursors:
            line.blockSignals(True)
            line.setPos(self._t)
            line.blockSignals(False)
        self._readout()

    def show_all(self) -> None:
        """Show the runs whole, after zooming in."""
        if self._rows:
            self._rows[0].setXRange(self._t_min, self._t_max, padding=0.01)

    def open_run(self, index: int) -> SessionReplay:
        """Open run ``index`` in :class:`~mne_rt.viz.SessionReplay`, at the cursor."""
        run = self._runs[index]
        if run._path is None:
            raise ValueError(f"{run.label} was given as a dict: open it with SessionReplay.")
        replay = SessionReplay(run._path)
        replay.seek(self._t + (self._offset(run) or 0.0))  # the run's own time
        replay.show()
        self._replays.append(replay)  # kept: a window nobody holds is collected
        return replay

    # Export

    def table(self, modality: Optional[str] = None) -> list[dict]:
        """One row per run: what the side panels show, for a spreadsheet.

        Parameters
        ----------
        modality : str | None
            The feature; ``None`` for the one shown.

        Returns
        -------
        rows : list of dict
            Each run's label, whether it is a transfer run, its time origin
            when aligned, its reward rate (%) over all judged windows and in
            each condition, the task and rest conditions with their means (in
            the reference's units), Cohen's d and the windows each had.
        """
        m = self._modality if modality is None else modality
        rates, effects, offsets = self.reward_rates(m), self.effects(m), self.offsets()
        rows = []
        for run in self._runs:
            e = effects[run.label]
            row = {"run": run.label, "transfer": e["transfer"], "feature": m}
            if self._align is not None:
                row[f"start_of_first_{self._align}_s"] = offsets[run.label]
            row["reward_rate_%"] = 100.0 * rates[run.label][_ALL]
            for cond in self._cond_colors:
                row[f"reward_rate_{cond}_%"] = 100.0 * rates[run.label][cond]
            row.update(
                {
                    "task": self._task,
                    "rest": self._rest,
                    "task_mean": e["task"],
                    "rest_mean": e["rest"],
                    "cohen_d": e["d"],
                    "n_task": e["n_task"],
                    "n_rest": e["n_rest"],
                    "values": _REFERENCES[self._reference],
                }
            )
            rows.append(row)
        return rows

    def save_table(self, fname, modality: Optional[str] = None) -> Path:
        """Save :meth:`table` as ``.csv`` or ``.tsv``; empty cells where a run has no value."""
        fname = Path(fname)
        if fname.suffix.lower() not in _TABLE_SEP:
            raise ValueError(f"Save the table as .csv or .tsv, not {fname.name!r}.")
        rows = self.table(modality)
        with open(fname, "w", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=list(rows[0]), delimiter=_TABLE_SEP[fname.suffix.lower()]
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: "" if isinstance(v, float) and not np.isfinite(v) else v
                        for k, v in row.items()
                    }
                )
        return fname

    def save_figure(self, fname) -> Path:
        """Save the window as it is drawn, as an image (``.png``, ``.jpg``)."""
        fname = Path(fname)
        if not self.centralWidget().grab().save(str(fname)):
            raise ValueError(f"Could not save the figure as {fname.name!r}.")
        return fname

    def _export(self) -> None:
        """The Export button: a figure and its table, side by side on disk."""
        fname, _ = QFileDialog.getSaveFileName(
            self, "Export the comparison", "run_comparison.png", "PNG image (*.png)"
        )
        if not fname:
            return
        png = Path(fname).with_suffix(".png")
        try:
            self.save_figure(png)
            table = self.save_table(png.with_suffix(".csv"))
        except (OSError, ValueError) as err:
            self.statusBar().showMessage(f"Could not export: {err}", 10000)
            return
        self.statusBar().showMessage(f"Saved {png.name} and {table.name}", 10000)

    # Drawing

    def _build_ui(self) -> None:
        self.setStyleSheet(_panel.QSS)
        central = QWidget(self)
        self.setCentralWidget(central)
        lay = QVBoxLayout(central)
        lay.setContentsMargins(6, 6, 6, 6)

        bar = QWidget(central)
        controls = QHBoxLayout(bar)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(_panel.key_label("Feature", bar))
        self._mod_box = QComboBox(bar)
        self._mod_box.addItems([_label_for(m) for m in self._mods])
        self._mod_box.setCurrentIndex(self._mods.index(self._modality))
        self._mod_box.currentIndexChanged.connect(lambda i: self.set_modality(self._mods[i]))
        self._mod_box.setEnabled(len(self._mods) > 1)
        controls.addWidget(self._mod_box)
        controls.addWidget(_panel.key_label("Values", bar))
        self._ref_box = QComboBox(bar)
        self._ref_box.addItems(list(_REFERENCES.values()))
        self._ref_box.setCurrentIndex(list(_REFERENCES).index(self._reference))
        self._ref_box.currentIndexChanged.connect(
            lambda i: self.set_reference(list(_REFERENCES)[i])
        )
        controls.addWidget(self._ref_box)
        # The conditions the effect compares; "—" for none.
        self._box_conds = [None, *self._cond_colors]
        for name in ("Task", "Rest"):
            controls.addWidget(_panel.key_label(name, bar))
            box = QComboBox(bar)
            box.addItems(["—", *map(str, self._cond_colors)])
            box.setEnabled(bool(self._cond_colors))
            controls.addWidget(box)
            setattr(self, f"_{name.lower()}_box", box)
        controls.addWidget(_panel.key_label("Align", bar))
        self._align_box = QComboBox(bar)
        self._align_box.addItems(
            ["Run start", *(f"First {c} block" for c in map(str, self._cond_colors))]
        )
        self._align_box.setEnabled(bool(self._cond_colors))
        self._align_box.setCurrentIndex(self._box_conds.index(self._align))
        self._align_box.currentIndexChanged.connect(lambda i: self.set_align(self._box_conds[i]))
        controls.addWidget(self._align_box)
        controls.addWidget(_panel.key_label("Layout", bar))
        self._layout_box = QComboBox(bar)
        self._layout_box.addItems(list(_LAYOUTS.values()))
        self._layout_box.setCurrentIndex(list(_LAYOUTS).index(self._layout))
        self._layout_box.currentIndexChanged.connect(lambda i: self.set_layout(list(_LAYOUTS)[i]))
        controls.addWidget(self._layout_box)
        self._task_box.setCurrentIndex(self._box_conds.index(self._task))
        self._rest_box.setCurrentIndex(self._box_conds.index(self._rest))
        self._task_box.currentIndexChanged.connect(
            lambda i: self.set_conditions(self._box_conds[i], self._rest)
        )
        self._rest_box.currentIndexChanged.connect(
            lambda i: self.set_conditions(self._task, self._box_conds[i])
        )
        whole = QPushButton("Whole runs", bar)
        whole.clicked.connect(self.show_all)
        controls.addWidget(whole)
        export = QPushButton("Export…", bar)
        export.setToolTip("Save the figure (PNG) and its table (CSV)")
        export.clicked.connect(self._export)
        controls.addWidget(export)
        controls.addStretch(1)
        lay.addWidget(bar)

        middle = QWidget(central)
        side_by_side = QHBoxLayout(middle)
        side_by_side.setContentsMargins(0, 0, 0, 0)
        self._view = pg.GraphicsLayoutWidget(middle)
        self._view.setBackground(_theme.BG)
        self._view.scene().sigMouseClicked.connect(self._clicked)
        side_by_side.addWidget(self._view, stretch=1)
        self._tabs = QTabWidget(middle)
        self._tabs.setFixedWidth(max(340, 100 + 60 * len(self._runs)))
        self._rates_view = pg.GraphicsLayoutWidget(self._tabs)
        self._rates_view.setBackground(_theme.BG)
        self._tabs.addTab(self._rates_view, "Reward rate")
        effect = QWidget(self._tabs)
        effect_lay = QVBoxLayout(effect)
        effect_lay.setContentsMargins(0, 4, 0, 0)
        self._metric_box = QComboBox(effect)
        self._metric_box.addItems(list(_METRICS.values()))
        self._metric_box.currentIndexChanged.connect(self._metric_changed)
        effect_lay.addWidget(self._metric_box)
        self._effect_view = pg.GraphicsLayoutWidget(effect)
        self._effect_view.setBackground(_theme.BG)
        effect_lay.addWidget(self._effect_view, stretch=1)
        self._tabs.addTab(effect, "Over runs")
        side_by_side.addWidget(self._tabs)
        lay.addWidget(middle, stretch=1)
        self._rows: list = []
        self._cursors: list = []

    def _time_label(self) -> str:
        return "Time in the run" if self._align is None else f"Time from the first {self._align}"

    def _missing(self, run, m: str) -> Optional[str]:
        if m not in run._values:
            return f"no {_label_for(m)} in this run"
        if self._reference == "baseline" and _baseline_of(run, m)[0] is None:
            return f"no baseline reference: {_baseline_of(run, m)[1]}"
        return None

    def _draw(self) -> None:
        self._view.clear()
        self._view.ci.layout.setColumnFixedWidth(1, 0)
        self._rows, self._cursors, self._run_of = [], [], {}
        px = _theme.pixel_ratio(self)
        m = self._modality
        color = _COLORS[self._mods.index(m) % len(_COLORS)]
        self._views = [self._view_of(r, m) for r in self._runs]
        self._t_min = min(v._t_min for v in self._views)
        self._t_max = max(v._t_max for v in self._views)
        lo, hi = self._value_range(m)
        if self._layout == "overlay":
            self._draw_overlay(m, (lo, hi), px)
            self._draw_rates()
            self._draw_effect()
            self.seek(self._t)
            return
        blocks = bool(self._cond_colors)
        if blocks:
            self._view.ci.layout.setColumnFixedWidth(1, _BLOCK_PX * px)
        row = 0
        for k, run in enumerate(self._runs):
            view = self._views[k]
            last = k == len(self._runs) - 1
            if self._cond_colors:  # above its run: the last row keeps the time axis
                strip = self._view.addPlot(row=row, col=0)
                strip.hideAxis("bottom")
                left = strip.getAxis("left")
                left.setWidth(90)
                left.setStyle(showValues=False)
                left.setPen(pg.mkPen(None))
                strip.setYRange(0, 1, padding=0)
                self._view.ci.layout.setRowFixedHeight(row, _STRIP_PX * px)
                _condition_bars(strip, view, self._cond_colors)
                self._axis(strip, k)
                row += 1
            pi = self._view.addPlot(row=row, col=0)
            _theme.style_axes(pi, px, values=last)
            name = f"{run.label} (transfer)" if self._transfer[k] else run.label
            if self._offset(run) is None:
                name += f" (no {self._align})"
            _theme.axis_label(pi, "left", name, color=_theme.LABEL_TEXT)
            pi.getAxis("left").setWidth(90)
            if last:
                _theme.axis_label(pi, "bottom", self._time_label(), units="s")
            else:
                pi.getAxis("bottom").setHeight(0)
            missing = self._missing(run, m)
            if missing is None:
                _reward_spans(pi, view, m)
                _paused_spans(pi, view)
                _threshold_steps(pi, view, m, px)
                pi.plot(
                    view._win_t1,
                    view._values[m],
                    pen=pg.mkPen(color, width=2 * px),
                    connect="finite",
                )
            else:
                text = pg.TextItem(missing, color=_theme.FG, anchor=(0.5, 0.5))
                text.setPos(0.5 * (self._t_min + self._t_max), 0.5 * (lo + hi))
                pi.addItem(text)
            # One scale over every run's values and thresholds: the runs compare.
            pi.setYRange(lo, hi, padding=0)
            self._axis(pi, k)
            if blocks:
                self._draw_blocks(row, k, m, (lo, hi), px, first=k == 0, last=last)
            row += 1
        self._draw_rates()
        self._draw_effect()
        self.seek(self._t)

    def _draw_overlay(self, m: str, yrange, px: float) -> None:
        """Every run on one plot, later runs brighter, transfer runs dashed;
        beside it each run's block average of the task condition."""
        pi = self._view.addPlot(row=0, col=0)
        _theme.style_axes(pi, px)
        _theme.axis_label(pi, "left", _label_for(m), color=_theme.LABEL_TEXT)
        pi.getAxis("left").setWidth(90)
        _theme.axis_label(pi, "bottom", self._time_label(), units="s")
        _theme.add_legend(pi)
        cond = self._task if self._task is not None else next(iter(self._cond_colors), None)
        bp = None
        if cond is not None:
            self._view.ci.layout.setColumnFixedWidth(1, _BLOCK_PX * px)
            bp = self._view.addPlot(row=0, col=1)
            _theme.style_axes(bp, px)
            bp.getAxis("left").setStyle(showValues=False)
            bp.getAxis("left").setWidth(8)
            bp.setTitle(
                f"Block average: {cond}", color=_theme.LABEL_TEXT, size=f"{_theme.LABEL_PT}pt"
            )
            _theme.axis_label(bp, "bottom", "Time in the block", units="s")
            bp.setMouseEnabled(x=False, y=False)
            bp.hideButtons()
            bp.getViewBox().setMenuEnabled(False)
        t_max = 1.0
        for k, (run, view) in enumerate(zip(self._runs, self._views)):
            name = f"{run.label} (transfer)" if self._transfer[k] else run.label
            if self._offset(run) is None:
                name += f" (no {self._align})"
            missing = self._missing(run, m)
            if missing is not None:
                name += f": {missing}"
            style = Qt.PenStyle.DashLine if self._transfer[k] else Qt.PenStyle.SolidLine
            pen = pg.mkPen(self._run_colors[k], width=2 * px, style=style)
            if missing is not None:  # named in the legend, with why it has no line
                pi.plot([], [], pen=pen, name=name)
                continue
            pi.plot(view._win_t1, view._values[m], pen=pen, connect="finite", name=name)
            if bp is not None:
                t, mean, _, _ = self.block_average(k, cond, m)
                if np.isfinite(mean).any():
                    t_max = max(t_max, float(np.nanmax(t)))
                    bp.plot(t, mean, pen=pen, connect="finite")
        pi.setYRange(*yrange, padding=0)
        self._axis(pi, None)
        if bp is not None:
            bp.setXRange(0, t_max, padding=0.02)
            bp.setYRange(*yrange, padding=0)

    def _draw_blocks(self, row, k, m, yrange, px, *, first, last) -> None:
        """Beside run ``k``'s row: each condition's block average, with its SD."""
        bp = self._view.addPlot(row=row, col=1)
        _theme.style_axes(bp, px, values=last)
        bp.getAxis("left").setStyle(showValues=False)
        bp.getAxis("left").setWidth(8)
        if first:
            bp.setTitle("Block average", color=_theme.LABEL_TEXT, size=f"{_theme.LABEL_PT}pt")
        if last:
            _theme.axis_label(bp, "bottom", "Time in the block", units="s")
        else:
            bp.getAxis("bottom").setHeight(0)
        bp.setMouseEnabled(x=False, y=False)
        bp.hideButtons()
        bp.getViewBox().setMenuEnabled(False)
        t_max = 1.0
        for cond, col in self._cond_colors.items():
            t, mean, sd, _ = self.block_average(k, cond, m)
            if not np.isfinite(mean).any():
                continue
            t_max = max(t_max, float(np.nanmax(t)))
            r, g, b = pg.mkColor(col).getRgb()[:3]
            if np.isfinite(sd).any():
                hi = pg.PlotCurveItem(t, mean + sd, pen=pg.mkPen(None), connect="finite")
                lo = pg.PlotCurveItem(t, mean - sd, pen=pg.mkPen(None), connect="finite")
                bp.addItem(pg.FillBetweenItem(hi, lo, brush=pg.mkBrush(r, g, b, 50)))
            bp.plot(t, mean, pen=pg.mkPen(col, width=2 * px), connect="finite")
        bp.setXRange(0, t_max, padding=0.02)
        bp.setYRange(*yrange, padding=0)

    def _metric_changed(self, i: int) -> None:
        self._metric = list(_METRICS)[i]
        self._draw_effect()

    def _draw_effect(self) -> None:
        """The chosen measure per run, the feedback runs' line, transfer runs hollow."""
        self._effect_view.clear()
        px = _theme.pixel_ratio(self)
        pi = self._effect_view.addPlot(row=0, col=0)
        _theme.style_axes(pi, px)
        pi.setMouseEnabled(x=False, y=False)
        pi.hideButtons()
        y, slope = self.learning_curve(self._metric)
        x = np.arange(y.size, dtype=float)
        unit = " (SD)" if self._metric == "task" and self._reference == "baseline" else ""
        title = _METRICS[self._metric] + unit
        if np.isfinite(slope):
            title += f"<br>slope {slope:+.3g} per run"
        if self._transfer.any():  # not a legend: it would cover a run's point
            title += "<br>hollow: transfer runs"
        pi.setTitle(title, color=_theme.LABEL_TEXT, size=f"{_theme.LABEL_PT}pt")
        pi.getAxis("bottom").setTicks([[(k, r.label) for k, r in enumerate(self._runs)]])
        pi.setXRange(-0.5, y.size - 0.5, padding=0)
        if self._metric == "effect":
            pi.addItem(pg.InfiniteLine(0.0, angle=0, pen=pg.mkPen(_theme.DIM, width=px)))
        if np.isfinite(slope):
            _, intercept = _slope(y, ~self._transfer)
            fx = x[~self._transfer & np.isfinite(y)]
            fx = np.array([fx.min(), fx.max()])
            pi.plot(
                fx,
                intercept + slope * fx,
                pen=pg.mkPen(_theme.FG, width=px, style=Qt.PenStyle.DashLine),
            )
        feedback = ~self._transfer & np.isfinite(y)
        transfer = self._transfer & np.isfinite(y)
        size = 10 * px
        pi.addItem(
            pg.ScatterPlotItem(
                x[feedback],
                y[feedback],
                size=size,
                brush=pg.mkBrush(_theme.FG),
                pen=pg.mkPen(_theme.BG, width=2 * px),
            )
        )
        if transfer.any():
            pi.addItem(
                pg.ScatterPlotItem(
                    x[transfer],
                    y[transfer],
                    size=size,
                    brush=pg.mkBrush(_theme.BG),
                    pen=pg.mkPen(_theme.FG, width=2 * px),
                )
            )
        if not np.isfinite(y).any():
            why = (
                "pick a task and a rest condition"
                if self._metric != "reward" and (self._task is None or self._rest is None)
                else "no run has a value"
            )
            text = pg.TextItem(why, color=_theme.FG, anchor=(0.5, 0.5))
            text.setPos(0.5 * (y.size - 1), 0)
            pi.addItem(text)

    def _value_range(self, m: str) -> tuple[float, float]:
        views = getattr(self, "_views", self._runs)
        parts = [r._values[m] for r in views if m in r._values]
        parts += [r._thresholds[m] for r in views if m in r._thresholds]
        v = np.concatenate(parts) if parts else np.zeros(0)
        v = v[np.isfinite(v)]
        if not v.size:
            return (-1.0, 1.0)
        lo, hi = float(v.min()), float(v.max())
        pad = 0.05 * (hi - lo) if hi > lo else max(abs(hi), 1.0) * 0.05
        return (lo - pad, hi + pad)

    def _axis(self, plot, run: int) -> None:
        """Time only, within the runs, all rows together; with the cursor."""
        plot.setMouseEnabled(x=True, y=False)
        plot.hideButtons()
        plot.getViewBox().setMenuEnabled(False)
        pad = 0.01 * (self._t_max - self._t_min)
        plot.setLimits(xMin=self._t_min - pad, xMax=self._t_max + pad, minXRange=1.0)
        plot.setXRange(self._t_min, self._t_max, padding=0.01)
        if self._rows:
            plot.setXLink(self._rows[0])
        self._rows.append(plot)
        self._run_of[plot] = run
        cursor = pg.InfiniteLine(self._t, movable=True, pen=pg.mkPen("#ffffff", width=2))
        cursor.sigPositionChanged.connect(lambda line: self.seek(line.value()))
        plot.addItem(cursor)
        self._cursors.append(cursor)

    def _draw_rates(self) -> None:
        """Each run's reward rate, overall and in each condition, as grouped bars."""
        self._rates_view.clear()
        px = _theme.pixel_ratio(self)
        pi = self._rates_view.addPlot(row=0, col=0)
        _theme.style_axes(pi, px)
        pi.setTitle("Reward rate (%)", color=_theme.LABEL_TEXT, size=f"{_theme.LABEL_PT}pt")
        pi.setMouseEnabled(x=False, y=False)
        pi.hideButtons()
        rates = self.reward_rates()
        groups = [_ALL, *self._cond_colors]
        colors = {
            _ALL: pg.mkColor(_theme.FG),
            **{c: pg.mkColor(v) for c, v in self._cond_colors.items()},
        }
        width = 0.8 / len(groups)
        if len(groups) > 1:  # bars named by condition
            pi.addLegend(offset=(5, 5), labelTextColor=_theme.TICK_TEXT)
        for g, group in enumerate(groups):
            x = np.arange(len(self._runs)) - 0.4 + width * (g + 0.5)
            h = np.array([100.0 * rates[r.label][group] for r in self._runs])
            if not np.isfinite(h).any():
                continue
            bars = pg.BarGraphItem(
                x=x[np.isfinite(h)],
                height=h[np.isfinite(h)],
                width=0.9 * width,
                brush=colors[group],
                pen=None,
                name=str(group),
            )
            pi.addItem(bars)
        pi.getAxis("bottom").setTicks([[(k, r.label) for k, r in enumerate(self._runs)]])
        pi.setXRange(-0.6, len(self._runs) - 0.4, padding=0)
        pi.setYRange(0, 100, padding=0.02)
        if self._modality not in {m for r in self._runs for m in r._rewarded}:
            text = pg.TextItem(
                "no protocol judged this feature", color=_theme.FG, anchor=(0.5, 0.5)
            )
            text.setPos(0.5 * (len(self._runs) - 1), 50)
            pi.addItem(text)

    def _readout(self) -> None:
        m = self._modality
        parts = [f"{self._t:.1f} s"]
        for run in self._views:
            w = _window_at(run, self._t) if self._t <= run._t_max else None  # ended
            if w is None or m not in w["values"] or not np.isfinite(w["values"][m]):
                parts.append(f"{run.label}: —")
                continue
            text = f"{run.label}: {w['values'][m]:.4g}"
            if w["rewarded"].get(m):
                text += " rewarded"
            if w["condition"] is not None:
                text += f" ({w['condition']})"
            parts.append(text)
        self.statusBar().showMessage("  |  ".join(parts))

    def _nearest_run(self, t: float, y: float) -> Optional[int]:
        m, best, best_d = self._modality, None, np.inf
        for k, view in enumerate(self._views):
            w = _window_at(view, t) if t <= view._t_max else None
            if w is None or m not in w["values"] or not np.isfinite(w["values"][m]):
                continue
            d = abs(w["values"][m] - y)
            if d < best_d:
                best, best_d = k, d
        return best

    def _clicked(self, event) -> None:
        """A click moves the cursor; a double click opens that run."""
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.scenePos()
        for plot in self._rows:
            vb = plot.getViewBox()
            if not vb.sceneBoundingRect().contains(pos):
                continue
            where = vb.mapSceneToView(pos)
            self.seek(where.x())
            if event.double():
                k = self._run_of[plot]
                if k is None:  # the overlay: the run whose value is nearest
                    k = self._nearest_run(where.x(), where.y())
                    if k is None:
                        return
                try:
                    self.open_run(k)
                except (OSError, ValueError) as err:
                    logger.warning("Could not open %s: %s", self._runs[k].label, err)
                    self.statusBar().showMessage(
                        f"Could not open {self._runs[k].label}: {err}", 10000
                    )
            return
