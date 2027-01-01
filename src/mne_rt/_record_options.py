"""The grouped options of :meth:`mne_rt.RTStream.record_main`.

``record_main`` takes its viewers, normalisation, tracking, outputs and saving
as one parameter each. This module checks them, fills in defaults, and maps
the separate parameters of 1.3 onto them, with a FutureWarning, until 1.5.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from typing import Any
from warnings import warn

VIEWERS = ("nf", "raw", "topo", "psd", "spectrogram", "brain", "connectivity", "operator")
DEFAULT_VIEWERS = ("nf", "raw")
VIEWER_OPTIONS = {
    "nf": {"time_window": 30.0, "smoothing": 0.3},
    "raw": {},
    "topo": {"bands": None, "smoothing": 1.0},
    "psd": {"fmin": 1.0, "fmax": 45.0, "band": None, "log": True, "smoothing": 0.5},
    "spectrogram": {"fmin": 1.0, "fmax": 45.0, "band": None, "span": 60.0, "relative": False},
    "brain": {"surf": "inflated", "mode": "power", "freq_range": (8.0, 13.0), "smoothing": 0.3},
    "connectivity": {},
    "operator": {"marks": ("blink", "movement", "talking")},
}
NORMALIZE = {"warmup": 10, "alpha": 0.0}
TRACK = {"artifact_rate": 100.0, "snr": (8.0, 13.0), "bad_channels": {}, "bad_windows": {}}
#: The detectors' entries take True or a dict of the detector's parameters.
_DETECTORS = ("bad_channels", "bad_windows")
DEFAULT_TRACK = {"artifact_rate": 100.0}
SAVE = ("raw", "tsv")
DEFAULT_SAVE = ("tsv",)

# 1.3's parameters: what each became, for the warning.
_RENAMED = {
    "show_raw_signal": 'viewers=[..., "raw"]',
    "show_nf_signal": 'viewers=[..., "nf"]',
    "show_topo": 'viewers=[..., "topo"]',
    "show_brain_activation": 'viewers=[..., "brain"]',
    "show_connectivity": 'viewers=[..., "connectivity"]',
    "time_window": 'viewer_options={"nf": {"time_window": ...}}',
    "display_smoothing": 'viewer_options={"nf": {"smoothing": ...}}',
    "topo_bands": 'viewer_options={"topo": {"bands": ...}}',
    "topo_display_smoothing": 'viewer_options={"topo": {"smoothing": ...}}',
    "brain_surf": 'viewer_options={"brain": {"surf": ...}}',
    "brain_mode": 'viewer_options={"brain": {"mode": ...}}',
    "brain_freq_range": 'viewer_options={"brain": {"freq_range": ...}}',
    "brain_display_smoothing": 'viewer_options={"brain": {"smoothing": ...}}',
    "zscore_normalize": "normalize=True",
    "zscore_warmup": 'normalize={"warmup": ...}',
    "zscore_alpha": 'normalize={"alpha": ...}',
    "osc_sender": "outputs=[osc_sender]",
    "lsl_sender": "outputs=[lsl_sender]",
    "save_raw": 'save=("raw", "tsv")',
    "save_tsv": 'save=("tsv",) or save=()',
    "track_artifact_rate": 'track={"artifact_rate": ...}',
    "artifact_threshold_uv": 'track={"artifact_rate": threshold_uv}',
    "track_snr": 'track={"snr": ...}',
    "snr_frange": 'track={"snr": (f_low, f_high)}',
}
_VIEWER_FLAGS = {
    "show_raw_signal": "raw",
    "show_nf_signal": "nf",
    "show_topo": "topo",
    "show_brain_activation": "brain",
    "show_connectivity": "connectivity",
}
_VIEWER_PARAMS = {
    "time_window": ("nf", "time_window"),
    "display_smoothing": ("nf", "smoothing"),
    "topo_bands": ("topo", "bands"),
    "topo_display_smoothing": ("topo", "smoothing"),
    "brain_surf": ("brain", "surf"),
    "brain_mode": ("brain", "mode"),
    "brain_freq_range": ("brain", "freq_range"),
    "brain_display_smoothing": ("brain", "smoothing"),
}


def _caller_level() -> int:
    """The stacklevel of the first frame outside mne_rt (its tests count as
    outside), so that the warning names the line that called record_main
    through however many of its wrappers."""
    pkg = os.path.dirname(os.path.abspath(__file__)) + os.sep
    tests = os.sep + "tests" + os.sep
    frame, level = sys._getframe(1), 1
    while frame is not None:
        name = os.path.abspath(frame.f_code.co_filename)
        if not name.startswith(pkg) or tests in name:
            return level
        frame, level = frame.f_back, level + 1
    return level


def _names(value, allowed: tuple, what: str) -> list[str]:
    if isinstance(value, str):
        value = [value]
    out = []
    for name in value:
        if name not in allowed:
            raise ValueError(f"{what} must be among {list(allowed)}, got {name!r}.")
        if name not in out:
            out.append(name)
    return out


def resolve(
    *,
    viewers,
    viewer_options,
    normalize,
    track,
    outputs,
    save,
    deprecated: dict[str, Any],
) -> SimpleNamespace:
    """Check the grouped options and apply 1.3's names on top of them.

    Returns the viewers to show, each viewer's options with defaults filled
    in, the normalisation (``None`` when off), the tracked measures, the OSC
    and LSL senders, and the files to save.
    """
    unknown = sorted(set(deprecated) - set(_RENAMED))
    if unknown:
        raise TypeError(f"record_main() got unexpected keyword argument(s) {unknown}.")
    if deprecated:
        hints = "; ".join(f"{k} -> {_RENAMED[k]}" for k in deprecated)
        warn(
            f"These record_main parameters are deprecated and will be removed in 1.5: {hints}.",
            FutureWarning,
            stacklevel=_caller_level(),
        )

    # Viewers
    shown = _names(DEFAULT_VIEWERS if viewers is None else viewers, VIEWERS, "viewers")
    for old, name in _VIEWER_FLAGS.items():
        if old in deprecated:
            if deprecated[old] and name not in shown:
                shown.append(name)
            elif not deprecated[old] and name in shown:
                shown.remove(name)
    given = {} if viewer_options is None else viewer_options
    if not isinstance(given, dict):
        raise TypeError(f"viewer_options must be a dict, got {type(given).__name__}.")
    options = {}
    for name, defaults in VIEWER_OPTIONS.items():
        own = given.get(name) or {}
        if not isinstance(own, dict):
            raise TypeError(
                f"viewer_options[{name!r}] must be a dict of options, got {type(own).__name__}."
            )
        bad = sorted(set(own) - set(defaults))
        if bad:
            raise ValueError(
                f"viewer_options[{name!r}] has unknown option(s) {bad}; "
                f"{name!r} takes {sorted(defaults) or 'none'}."
            )
        options[name] = {**defaults, **own}
    bad = sorted(set(given) - set(VIEWER_OPTIONS))
    if bad:
        raise ValueError(
            f"viewer_options has unknown viewer(s) {bad}; viewers are {list(VIEWERS)}."
        )
    for old, (name, key) in _VIEWER_PARAMS.items():
        if old in deprecated:
            options[name][key] = deprecated[old]
    psd = options["psd"]
    if not 0.0 <= psd["fmin"] < psd["fmax"]:
        raise ValueError(
            'viewer_options["psd"]: fmin must be at least 0 and below fmax, got '
            f"{psd['fmin']} and {psd['fmax']}."
        )
    if psd["band"] is not None and not (len(psd["band"]) == 2 and psd["band"][0] < psd["band"][1]):
        raise ValueError(f'viewer_options["psd"]: band must be (f_low, f_high), got {psd["band"]}.')
    spec = options["spectrogram"]
    if not 0.0 <= spec["fmin"] < spec["fmax"]:
        raise ValueError(
            'viewer_options["spectrogram"]: fmin must be at least 0 and below fmax, got '
            f"{spec['fmin']} and {spec['fmax']}."
        )
    if spec["band"] is not None and not (
        len(spec["band"]) == 2 and spec["band"][0] < spec["band"][1]
    ):
        raise ValueError(
            f'viewer_options["spectrogram"]: band must be (f_low, f_high), got {spec["band"]}.'
        )
    if not (
        isinstance(spec["span"], (int, float)) and float(spec["span"]) in (30.0, 60.0, 120.0, 300.0)
    ):
        raise ValueError(
            f'viewer_options["spectrogram"]: span must be 30, 60, 120 or 300 s, got {spec["span"]}.'
        )
    marks = options["operator"]["marks"]
    if isinstance(marks, str) or not all(isinstance(m, str) and m.strip() for m in marks):
        raise ValueError(
            f'viewer_options["operator"]: marks must be a list of labels, got {marks!r}.'
        )
    if len(marks) > 9:
        raise ValueError(
            f'viewer_options["operator"]: at most 9 marks (keys 1 to 9), got {len(marks)}.'
        )
    if not 0.0 < psd["smoothing"] <= 1.0:
        raise ValueError(
            f'viewer_options["psd"]: smoothing must be in (0, 1], got {psd["smoothing"]}.'
        )

    # Normalisation
    if isinstance(normalize, dict):
        bad = sorted(set(normalize) - set(NORMALIZE))
        if bad:
            raise ValueError(
                f"normalize has unknown option(s) {bad}; it takes {sorted(NORMALIZE)}."
            )
        norm, on = {**NORMALIZE, **normalize}, True
    elif isinstance(normalize, bool):
        norm, on = dict(NORMALIZE), normalize
    else:
        raise TypeError(f"normalize must be a bool or a dict, got {type(normalize).__name__}.")
    on = bool(deprecated.get("zscore_normalize", on))
    if "zscore_warmup" in deprecated:
        norm["warmup"] = deprecated["zscore_warmup"]
    if "zscore_alpha" in deprecated:
        norm["alpha"] = deprecated["zscore_alpha"]

    # Tracked measures
    if track is not None and not isinstance(track, dict):
        raise TypeError(
            f"track must be a dict such as {{'artifact_rate': 100.0}}, got {type(track).__name__}."
        )
    given = dict(DEFAULT_TRACK) if track is None else dict(track)
    bad = sorted(set(given) - set(TRACK))
    if bad:
        raise ValueError(f"track has unknown measure(s) {bad}; it takes {sorted(TRACK)}.")
    # A threshold given the old way turns the artifact rate on, as it was on by
    # default in 1.3; a band without track_snr was ignored then, and still is.
    if deprecated.get(
        "track_artifact_rate", "artifact_rate" in given or "artifact_threshold_uv" in deprecated
    ):
        given["artifact_rate"] = deprecated.get(
            "artifact_threshold_uv", given.get("artifact_rate", True)
        )
    else:
        given.pop("artifact_rate", None)
    if deprecated.get("track_snr", "snr" in given):
        given["snr"] = deprecated.get("snr_frange") or given.get("snr", True)
    else:
        given.pop("snr", None)
    for k in _DETECTORS:
        v = given.get(k)
        if v is not None and not isinstance(v, (bool, dict)):
            raise TypeError(
                f"track[{k!r}] takes True or a dict of the detector's parameters, "
                f"got {type(v).__name__}."
            )
    tracked = {
        k: TRACK[k] if v is True or v is None else v for k, v in given.items() if v is not False
    }

    # Outputs
    senders = list(outputs or [])
    for old in ("osc_sender", "lsl_sender"):
        if deprecated.get(old) is not None:
            senders.append(deprecated[old])
    from mne_rt._sender import FeedbackSender
    from mne_rt.lsl_output import LSLSender, _push_replaced
    from mne_rt.viz.monitor import SessionMonitor

    sends, kinds, monitors = [], set(), []
    for s in {id(s): s for s in senders}.values():  # once each
        if isinstance(s, SessionMonitor):
            monitors.append(s)
            continue
        # A stand-in (Mock(spec=LSLSender)) passes isinstance through __class__, but
        # its type is not the class: it is sent as 1.3 sent the class it stands in for.
        stand_in = isinstance(s, FeedbackSender) and not issubclass(type(s), FeedbackSender)
        if stand_in and issubclass(s.__class__, LSLSender):
            # 1.3 called its push(); a test may check that, so it still does, warned.
            warn(
                "record_main sends through send_all() from 1.4: a stand-in for LSLSender is "
                "sent through push() until 1.6, when that goes.",
                FutureWarning,
                stacklevel=_caller_level(),
            )
            s, osc_names = _PushOnly(s), False
        elif stand_in:
            osc_names = bool(getattr(s.__class__, "address_safe_names", False))
        # Looked up on the class, statically, so it is what the class defines.
        elif isinstance(s, LSLSender) and _push_replaced(s):
            # A 1.3 subclass that overrides push(): record_main called it then.
            warn(
                f"{type(s).__name__}'s push replaces LSLSender.push, which is deprecated and "
                "will be removed in 1.6: override send_all() instead.",
                FutureWarning,
                stacklevel=_caller_level(),
            )
            # Warned once here, not per window when the override calls super().push().
            s._push_warned = True
            s, osc_names = _PushOnly(s), False
        elif isinstance(s, FeedbackSender):
            if _defined(s, "send_all") is FeedbackSender.send_all and "send_all" not in vars(s):
                # Each window would raise, and the session would run with no feedback.
                raise TypeError(
                    f"{type(s).__name__} does not implement send_all(), the method "
                    "record_main sends each window's values through."
                )
            osc_names = bool(s.address_safe_names)
        elif hasattr(s, "send_all"):  # 1.3 took any object with OSCSender's send_all
            osc_names = True
        elif hasattr(s, "push"):  # ... or with LSLSender's push
            warn(
                f"An output with push() but no send_all() ({type(s).__name__}) is "
                "deprecated and will be removed in 1.6: subclass mne_rt.FeedbackSender "
                "and implement send_all().",
                FutureWarning,
                stacklevel=_caller_level(),
            )
            s, osc_names = _PushOnly(s), False
        else:
            raise TypeError(
                "outputs takes FeedbackSender (OSCSender, LSLSender or your own) and "
                f"SessionMonitor objects; {type(s).__name__} is none of them."
            )
        sends.append((s, osc_names))
        kinds.add(
            "osc" if osc_names else "lsl" if isinstance(s, (LSLSender, _PushOnly)) else "custom"
        )

    # Files
    files = _names(DEFAULT_SAVE if save is None else save, SAVE, "save")
    for old, name in (("save_raw", "raw"), ("save_tsv", "tsv")):
        if old in deprecated:
            if deprecated[old] and name not in files:
                files.append(name)
            elif not deprecated[old] and name in files:
                files.remove(name)

    return SimpleNamespace(
        viewers=shown,
        viewer_options=options,
        normalize=norm if on else None,
        track=tracked,
        senders=sends,
        outputs=[k for k in ("osc", "lsl", "custom") if k in kinds],
        monitors=monitors,
        save=files,
    )


class _PushOnly:
    """An output of 1.3's LSLSender shape, with push() and no send_all()."""

    def __init__(self, sender):
        self._sender = sender

    def send_all(self, modalities, values):
        self._sender.push(modalities, values)

    def __getattr__(self, name):  # its stream_name, for the failure warning
        return getattr(self._sender, name)


def _defined(sender, name: str):
    """``name`` as the sender's class defines it, or None: never a mock's stand-in."""
    import inspect

    try:
        return inspect.getattr_static(type(sender), name)
    except AttributeError:
        return None
