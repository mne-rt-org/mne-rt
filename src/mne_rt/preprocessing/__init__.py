"""Artifact correction and bad-channel detection, window by window.

As MNE's :mod:`mne.preprocessing`, for a live stream: each corrector is fitted
on the baseline and then applied to every window of the session.
"""

from .adaptive_gedai import AdaptiveMultibandGEDAIDenoiser
from .asr import ASRDenoiser
from .bad_channel_detector import BadChannelDetector
from .gedai import GEDAIDenoiser
from .lms import AdaptiveLMSFilter
from .maxwell import RTMaxwellFilter
from .orica import ORICA
from .riemannian_potato import RiemannianPotatoDetector

__all__ = [
    "ASRDenoiser",
    "AdaptiveLMSFilter",
    "AdaptiveMultibandGEDAIDenoiser",
    "BadChannelDetector",
    "GEDAIDenoiser",
    "ORICA",
    "RTMaxwellFilter",
    "RiemannianPotatoDetector",
]
