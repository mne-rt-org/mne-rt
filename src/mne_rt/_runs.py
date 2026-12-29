"""Saved runs, read and compared without Qt.

What :class:`~mne_rt.viz.SessionReplay` and :class:`~mne_rt.viz.RunComparison`
draw, and what :meth:`~mne_rt.RTStream.create_report` tabulates, so the
report needs no Qt.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np

from mne_rt._logging import logger
from mne_rt.viz._labels import _label_for

ALL = "all windows"


# Reading a saved session


def _floats(values) -> np.ndarray:
    """A saved column as floats, ``None`` (a window with no value) as NaN."""
    return np.array([np.nan if v is None else float(v) for v in values], dtype=float)


def _per_window(values, n: int) -> np.ndarray:
    """A per-window column, NaN where a short one (a file written in part) ends."""
    out = np.full(n, np.nan)
    v = _floats(values)[:n]
    out[: v.size] = v
    return out


def _flags(values, n: int) -> np.ndarray:
    """A per-window flag column, one per window: False where a short one ends."""
    out = np.zeros(n, dtype=bool)
    v = np.asarray(values or [], dtype=bool)[:n]
    out[: v.size] = v
    return out


def _read_debrief(payload: dict) -> list[dict]:
    """The ``"debrief"`` notes, a dict each; a column short or missing is filled."""
    deb = payload.get("debrief") or {}
    cols = {k: list(deb.get(k, [])) for k in ("kind", "text", "written")}
    out, skipped = [], 0
    for i, t in enumerate(list(deb.get("onset", []))):
        try:
            t = float(t)
        except (TypeError, ValueError):
            t = float("nan")
        if not np.isfinite(t):
            skipped += 1
            continue
        text = str(cols["text"][i]) if i < len(cols["text"]) else ""
        kind = str(cols["kind"][i]) if i < len(cols["kind"]) else ("note" if text else "mark")
        written = str(cols["written"][i]) if i < len(cols["written"]) else ""
        out.append({"onset": t, "kind": kind, "text": text, "written": written})
    if skipped:
        logger.warning("Debrief: %d note(s) without a valid time left out.", skipped)
    return sorted(out, key=lambda d: d["onset"])


def load_session(ns, payload: dict) -> None:
    """Fill ``ns`` with a saved session's windows, values, rewards and events."""
    meta = payload.get("meta", {})
    windows = payload.get("windows") or {}
    if not windows.get("onset"):
        raise ValueError(
            "The session has no window times (its stream had not timestamped "
            "any window), so it cannot be replayed."
        )
    data = payload.get("data", {})
    ns._mods = [m for m in meta.get("modalities", data) if m in data]
    if not ns._mods:
        raise ValueError("The session has no feature to replay.")
    ns._t0_lsl = meta.get("t0_lsl")
    onset = _floats(windows["onset"])
    n = len(onset)
    dur = _floats(windows.get("duration", [meta.get("winsize_s", np.nan)] * n))
    ns._win_t0, ns._win_t1 = onset, onset + dur
    # Each window's own stretch of time, from the previous window's end to its
    # own, where its value is drawn: windows overlap, so their full extents
    # would too. Never longer than the window (after a gap, say).
    prev = np.concatenate([[-np.inf], ns._win_t1[:-1]])
    ns._slot_t0 = np.fmax(np.nan_to_num(prev, nan=-np.inf), ns._win_t0)
    ns._values = {m: _per_window(data[m], n) for m in ns._mods}
    ns._rewarded = {}
    ns._judged = {}
    for m in ns._mods:
        r, magnitude = data.get(f"rewarded_{m}"), data.get(f"reward_{m}")
        if r is not None:  # saved from 1.4
            ns._rewarded[m] = np.nan_to_num(_per_window(r, n)) > 0
            if m in (meta.get("rewarded_unjudged") or ()):
                ns._judged[m] = np.isfinite(_per_window(r, n))
        elif magnitude is not None:  # before: a rewarded window of magnitude 0 is missed
            ns._rewarded[m] = np.nan_to_num(_per_window(magnitude, n)) > 0
    # The level each window was judged against (saved from 1.4), NaN where none.
    ns._thresholds = {
        m: _per_window(data[f"threshold_{m}"], n)
        for m in ns._mods
        if data.get(f"threshold_{m}") is not None
    }
    ns._conditions = list(windows.get("condition") or [None] * n)
    ns._paused = _flags(windows.get("paused"), n)
    ns._rejected = _flags(windows.get("rejected"), n)
    ns._gated = _flags(windows.get("gated"), n)
    ns._artifact = _flags(windows.get("artifact"), n)
    snr = data.get("snr_db")
    ns._snr = _floats(snr)[:n] if snr is not None else None
    # A channel found bad, at the end of the window that found it.
    ns._bad_found = {}
    for ch, k in (meta.get("bad_channels_found") or {}).items():
        if 0 <= int(k) < n and np.isfinite(ns._win_t1[int(k)]):
            ns._bad_found[str(ch)] = float(ns._win_t1[int(k)])

    def _rel(times):
        return _floats(times) - ns._t0_lsl if ns._t0_lsl is not None else np.full(0, np.nan)

    markers = payload.get("markers") or {}
    ns._marker_t = _rel(markers.get("onset_lsl", []))
    names = {int(c): str(k) for k, c in (meta.get("marker_id") or {}).items()}
    ns._marker_label = [
        names.get(int(c), str(c)) for c in list(markers.get("code", []))[: ns._marker_t.size]
    ]
    op = payload.get("operator") or {}
    ns._op_t = _rel(op.get("onset_lsl", []))
    ns._op_kind = list(op.get("kind", []))[: ns._op_t.size]
    ns._op_text = list(op.get("text", []))[: ns._op_t.size]
    ns._debrief = _read_debrief(payload)
    ns._outputs = meta.get("feedback_outputs")
    ns._meta = meta
    finite = ns._win_t1[np.isfinite(ns._win_t1)]
    ns._t_min = float(np.nanmin(ns._win_t0)) if np.isfinite(ns._win_t0).any() else 0.0
    ns._t_max = float(finite.max()) if finite.size else 1.0


def judged(ns, m: str) -> np.ndarray:
    """The windows whose ``m`` the protocol judged, from a loaded session.

    Where the session saved which (``rewarded_`` n/a where not), those; else
    where it saved the level each window was judged against, the windows with
    one; for an older file, those whose feedback was on.
    """
    if m not in ns._rewarded:
        return np.zeros(ns._win_t0.size, dtype=bool)
    if m in getattr(ns, "_judged", {}):
        return ns._judged[m]
    thr = ns._thresholds.get(m)
    if thr is not None and np.isfinite(thr).any():
        return np.isfinite(thr)
    return ~ns._paused & ~ns._gated & np.isfinite(ns._values[m])


# Several runs


def run_label(path: Optional[Path], k: int) -> str:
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


def load_runs(fnames, labels: Optional[list] = None) -> list:
    """Each saved session (a path or its contents) read, with its label."""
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
            load_session(ns, payload)
        except ValueError as err:
            raise ValueError(f"{path.name if path else f'Run {k + 1}'}: {err}") from None
        ns._path = path
        ns.label = str(labels[k]) if labels is not None else run_label(path, k)
        runs.append(ns)
    if labels is None:
        _unique_labels(runs)
    return runs


def conditions(runs) -> list:
    """The conditions the runs have, in the order they first appear."""
    return list(dict.fromkeys(c for r in runs for c in r._conditions if c is not None))


def task_and_rest(conds: list, task: Optional[str], rest: Optional[str]):
    """``(task, rest)``, each guessed when ``None``: a condition named like
    ``rest``, and the first other one."""
    if rest is None:
        rest = next((c for c in conds if "rest" in str(c).lower() and c != task), None)
    if task is None:
        task = next((c for c in conds if c != rest), None)
    return task, rest


def blocks(conds) -> list[tuple[str, int, int]]:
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


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    """``(mean(a) - mean(b))`` over their pooled SD; NaN under two values each."""
    if a.size < 2 or b.size < 2:
        return np.nan
    pooled = np.sqrt(
        ((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2)
    )
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else np.nan


def baseline_of(run, m: str) -> tuple[Optional[tuple[float, float]], str]:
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


def slope(y: np.ndarray, keep: np.ndarray) -> tuple[float, float]:
    """The least-squares line ``(slope, intercept)`` over the runs kept, by run order."""
    x = np.arange(y.size, dtype=float)
    ok = keep & np.isfinite(y)
    if ok.sum() < 2:
        return np.nan, np.nan
    s, intercept = np.polyfit(x[ok], y[ok], 1)
    return float(s), float(intercept)


def offset(run, align: Optional[str]) -> Optional[float]:
    """The run's time origin: its first block of ``align`` (``0.0`` for none),
    ``None`` when it has no such block."""
    if align is None:
        return 0.0
    k = next((i for i, c in enumerate(run._conditions) if c == align), None)
    return None if k is None else float(run._slot_t0[k])


def view_of(run, m: str, reference: str = "recorded", shift: float = 0.0):
    """The run with ``m`` (and its thresholds) as recorded or as the change from
    its baseline in SDs, and its times ``shift`` seconds earlier."""
    if reference == "recorded" and shift == 0.0:
        return run
    view = SimpleNamespace(**vars(run))
    if reference == "baseline":
        ref, _ = baseline_of(run, m)
        mu, sd = ref if ref is not None else (np.nan, np.nan)
        view._values = {**run._values}
        view._thresholds = {**run._thresholds}
        for d in (view._values, view._thresholds):
            if m in d:
                d[m] = (np.asarray(d[m], dtype=float) - mu) / sd
    if shift:
        for name in ("_win_t0", "_win_t1", "_slot_t0"):
            setattr(view, name, getattr(run, name) - shift)
        view._t_min, view._t_max = run._t_min - shift, run._t_max - shift
    return view


def usable(view, m: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The run's values, conditions and the windows that count: a value, not paused."""
    v = np.asarray(view._values.get(m, np.full(view._win_t0.size, np.nan)), dtype=float)
    n = v.size
    conds = np.array(
        list(view._conditions[:n]) + [None] * (n - len(view._conditions)), dtype=object
    )
    paused = view._paused[:n] if view._paused.size >= n else np.zeros(n, dtype=bool)
    return v, conds, np.isfinite(v) & ~paused


def block_average(view, m: str, condition: str):
    """``m`` over the run's blocks of ``condition``, aligned to each block's start:
    ``(times, mean, sd, n_blocks)``."""
    v, conds, ok = usable(view, m)
    found = [(a, b) for c, a, b in blocks(conds) if c == condition]
    if not found:
        empty = np.zeros(0)
        return empty, empty, empty, np.zeros(0, dtype=int)
    longest = max(found, key=lambda ab: ab[1] - ab[0])
    grid = np.full((len(found), longest[1] - longest[0]), np.nan)
    for row, (a, b) in enumerate(found):
        grid[row, : b - a] = np.where(ok[a:b], v[a:b], np.nan)
    a = longest[0]
    times = view._win_t1[a : longest[1]] - view._win_t0[a]
    count = np.isfinite(grid).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, np.nansum(grid, axis=0) / np.maximum(count, 1), np.nan)
        dev = np.where(np.isfinite(grid), grid - mean, 0.0)
        sd = np.where(count > 1, np.sqrt((dev**2).sum(axis=0) / np.maximum(count - 1, 1)), np.nan)
    return times, mean, sd, count


def effect(view, m: str, task: Optional[str], rest: Optional[str]) -> dict:
    """The run's task and rest means, Cohen's d of task against rest, and the
    windows each had."""
    v, conds, ok = usable(view, m)
    a = v[ok & (conds == task)] if task is not None else np.zeros(0)
    b = v[ok & (conds == rest)] if rest is not None else np.zeros(0)
    return {
        "task": float(a.mean()) if a.size else np.nan,
        "rest": float(b.mean()) if b.size else np.nan,
        "d": cohen_d(a, b),
        "n_task": int(a.size),
        "n_rest": int(b.size),
    }


def reward_rates(run, m: str, conds: list) -> dict[str, float]:
    """The run's reward rate over its judged windows and in each of ``conds``,
    0 to 1; NaN where it has none."""
    judged_ = judged(run, m)
    rewarded = run._rewarded.get(m, np.zeros(judged_.size, dtype=bool))
    cond = np.array(
        run._conditions[: judged_.size] + [None] * (judged_.size - len(run._conditions)),
        dtype=object,
    )
    rates = {ALL: float(rewarded[judged_].mean()) if judged_.any() else np.nan}
    for c in conds:
        mask = judged_ & (cond == c)
        rates[c] = float(rewarded[mask].mean()) if mask.any() else np.nan
    return rates


def table_rows(runs, views, m, *, conds, task, rest, transfer, offsets, align, values):
    """One row per run: its reward rates (%), task and rest means, Cohen's d."""
    rows = []
    for k, (run, view) in enumerate(zip(runs, views)):
        e = effect(view, m, task, rest)
        rates = reward_rates(run, m, conds)
        row = {"run": run.label, "transfer": bool(transfer[k]), "feature": m}
        if align is not None:
            row[f"start_of_first_{align}_s"] = offsets[k]
        row["reward_rate_%"] = 100.0 * rates[ALL]
        for c in conds:
            row[f"reward_rate_{c}_%"] = 100.0 * rates[c]
        row.update(
            {
                "task": task,
                "rest": rest,
                "task_mean": e["task"],
                "rest_mean": e["rest"],
                "cohen_d": e["d"],
                "n_task": e["n_task"],
                "n_rest": e["n_rest"],
                "values": values,
            }
        )
        rows.append(row)
    return rows


# A subject's runs


def _entity(f: Path, key: str) -> Optional[str]:
    m = re.search(rf"(?:^|_){key}-([^_]+)", f.name)
    return m.group(1) if m else None


def _natural(text: Optional[str]):
    return [(0, int(x), "") if x.isdigit() else (1, 0, x) for x in re.split(r"(\d+)", text or "")]


def subject_runs(path, bids_task: Optional[str] = None) -> tuple[list[Path], list[str], list]:
    """A subject's saved runs in the order they were recorded.

    Returns the files, their labels (``run 2``, or ``ses-01 run 2`` with
    several sessions) and their start times (``None`` where not saved). Files
    without a saved start time are ordered by session, then run.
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
    subjects = sorted({s for f, _ in found if (s := _entity(f, "sub")) is not None})
    if len(subjects) > 1:
        raise ValueError(
            f"{path} has runs of several subjects, {subjects}: give one subject's folder."
        )
    tasks = sorted({t for f, _ in found if (t := _entity(f, "task")) is not None})
    if bids_task is not None:
        found = [(f, t) for f, t in found if _entity(f, "task") == bids_task]
    elif len(tasks) > 1:
        raise ValueError(f"{path} has runs of several tasks, {tasks}: pick one with bids_task=.")

    def by_name(item):
        f = item[0]
        return (_natural(_entity(f, "ses")), _natural(_entity(f, "run")), f.name)

    if all(t for _, t in found):
        found.sort(key=lambda item: (item[1], by_name(item)))
    else:
        found.sort(key=by_name)
    files = [f for f, _ in found]
    sessions = {_entity(f, "ses") for f in files}
    labels = []
    for k, f in enumerate(files):
        ses, run = _entity(f, "ses"), run_label(f, k)
        labels.append(f"ses-{ses} {run}" if ses and len(sessions) > 1 else run)
    return files, labels, [t for _, t in found]
