"""MNE-RT — real-time M/EEG signal processing.

MNE-RT is an open-source Python package for **real-time processing and
visualisation of M/EEG data**.

Main entry points
-----------------
:class:`~mne_rt.RTStream`
    Real-time M/EEG session controller — LSL streaming, artifact correction,
    feature extraction, and visualisation.
:class:`~mne_rt.RTEpochs`
    Event-triggered epoch accumulator with per-trial feature statistics.
:class:`~mne_rt.RTDecode`
    Fit-offline / predict-online single-trial decoder built from
    :mod:`mne.decoding`, wired into :class:`~mne_rt.RTStream` as the
    ``"decode"`` modality via :meth:`~mne_rt.RTStream.set_decoder`.
:class:`~mne_rt.viz.NFPlot`
    Scrolling multi-channel real-time NF signal monitor (Qt + pyqtgraph).
:class:`~mne_rt.viz.RawPlot`
    Scrolling raw M/EEG channel viewer (Qt + pyqtgraph).
:class:`~mne_rt.viz.TopoPlot`
    Live-updating scalp-layout ERP display — one mini-plot per electrode,
    ±SEM shading, re-referencing, and unit-aware amplitude display.
:class:`~mne_rt.viz.ButterflyPlot`
    All channels overlaid per condition, coloured by scalp region.
:class:`~mne_rt.viz.TFRPlot`
    Real-time Morlet wavelet time-frequency representation per channel.
:class:`~mne_rt.viz.CompareEvoked`
    Large per-channel ERP comparison with ±SEM ribbons, peak markers, and
    a clickable scalp-topomap in the sidebar for interactive channel selection.
:class:`~mne_rt.viz.BrainPlot`
    Interactive 3D cortical surface with activity overlay (PyVista).
:class:`~mne_rt.preprocessing.ORICA`
    Online Recursive ICA for real-time artifact removal.
:class:`~mne_rt.preprocessing.GEDAIDenoiser`
    GED-based spatial filter for artifact identification and removal.
:class:`~mne_rt.preprocessing.AdaptiveMultibandGEDAIDenoiser`
    Real-time adaptive multiband GEDAI — per-band causal filtering and
    GED with a covariance time constant that scales with each band's
    characteristic period, adapted from pyGEDAI's
    ``AdaptiveMultibandGedai`` for streaming, chunk-by-chunk use.

Verbosity
---------
All public methods accept a ``verbose`` keyword argument following
MNE's convention.  You can also set the package-wide level::

    import mne_rt
    mne_rt.set_log_level("INFO")   # or True / False / "DEBUG" / "WARNING"
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("mne-rt")
except PackageNotFoundError:
    __version__ = "0.0.0"

from mne_rt import io, simulation
from mne_rt._logging import logger, set_log_level  # noqa: F401 — public API
from mne_rt._modality import Modality, SessionContext, register_modality
from mne_rt._sender import FeedbackSender
from mne_rt.combiners import (  # noqa: F401 — public API
    FeatureCombiner,
    GeometricMeanCombiner,
    LearnedCombiner,
    WeightedSumCombiner,
    ZScoredNormCombiner,
)
from mne_rt.decoding import RTDecode
from mne_rt.lsl_output import LSLSender
from mne_rt.osc import OSCSender
from mne_rt.preprocessing import ORICA, GEDAIDenoiser
from mne_rt.preprocessing.adaptive_gedai import AdaptiveMultibandGEDAIDenoiser
from mne_rt.preprocessing.asr import ASRDenoiser
from mne_rt.preprocessing.bad_channel_detector import BadChannelDetector
from mne_rt.preprocessing.lms import AdaptiveLMSFilter
from mne_rt.preprocessing.maxwell import RTMaxwellFilter
from mne_rt.protocols import (
    LinearTrendProtocol,
    PercentileProtocol,
    ThresholdProtocol,
    ZScoreProtocol,
)
from mne_rt.rt_epochs import RTEpochs
from mne_rt.rt_stream import ArrayStream, MarkerArrayStream, RTStream
from mne_rt.source import (  # noqa: F401 — public API
    ROI,
    ROI_ALIASES,
    SourceModel,
    list_rois,
    resolve_rois,
)

# The viewers, from mne_rt.viz when first used: they need Qt, and importing
# mne_rt must not (a session without windows, the report, the CLI's help).
_VIEWERS = (
    "BrainPlot",
    "ButterflyPlot",
    "CompareEvoked",
    "EpochPlot",
    "NFPlot",
    "RawPlot",
    "TFRPlot",
    "TopomapPlot",
    "TopoPlot",
)


def __getattr__(name: str):
    if name in _VIEWERS:
        from mne_rt import viz

        return getattr(viz, name)
    if name == "SessionMonitor":
        from warnings import warn

        from mne_rt.viz import SessionMonitor

        warn(
            "mne_rt.SessionMonitor is deprecated and will be removed in 1.6: use "
            "mne_rt.viz.SessionMonitor, as MNE keeps its viewers in mne.viz.",
            FutureWarning,
            stacklevel=2,
        )
        return SessionMonitor
    if name in ("tools", "monitor"):
        # Deprecated until 1.6, and nothing here imports them any more: loaded
        # when used, as ``mne_rt.tools.X`` still worked after ``import mne_rt``.
        import importlib

        return importlib.import_module(f"mne_rt.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_VIEWERS))


__all__ = [
    "RTStream",
    "ArrayStream",
    "MarkerArrayStream",
    "RTEpochs",
    "RTDecode",
    "Modality",
    "SessionContext",
    "register_modality",
    "BrainPlot",
    "NFPlot",
    "RawPlot",
    "EpochPlot",
    "TopomapPlot",
    "TopoPlot",
    "ButterflyPlot",
    "TFRPlot",
    "CompareEvoked",
    "ORICA",
    "GEDAIDenoiser",
    "AdaptiveMultibandGEDAIDenoiser",
    "AdaptiveLMSFilter",
    "ASRDenoiser",
    "RTMaxwellFilter",
    "ThresholdProtocol",
    "ZScoreProtocol",
    "PercentileProtocol",
    "LinearTrendProtocol",
    "BadChannelDetector",
    "FeedbackSender",
    "OSCSender",
    "LSLSender",
    "FeatureCombiner",
    "WeightedSumCombiner",
    "GeometricMeanCombiner",
    "ZScoredNormCombiner",
    "LearnedCombiner",
    "ROI",
    "ROI_ALIASES",
    "SourceModel",
    "list_rois",
    "resolve_rois",
    "set_log_level",
    "logger",
    "__version__",
]
