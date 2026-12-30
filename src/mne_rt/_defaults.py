"""Each modality's default parameters.

The modalities still written as ``_<name>`` methods of ``ModalityMixin``,
keyed by that name. A modality written as a class takes its defaults from its
constructor's signature instead (see ``mne_rt._modality.modality_defaults``).
:func:`~mne_rt.tools.get_params` starts from these and applies
``modality_params`` on top; the modalities page renders them as tables.
Frequency ranges are ``[low, high]`` in Hz.
"""

from __future__ import annotations

MODALITY_DEFAULTS: dict[str, dict] = {
    # Decoding: the probability of decoder.classes_[class_index]
    "decode": {
        "class_index": 1,
    },
}
