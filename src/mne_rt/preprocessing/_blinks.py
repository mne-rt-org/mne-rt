"""Blink templates (ICLabel) and LMS blink removal."""

import importlib.util

from mne.preprocessing import ICA
from mne_icalabel import label_components


def remove_blinks_lms(data, ref_ch_idx=0, n_taps=5, mu=0.05, sfreq=None):
    """Remove blink artifacts from EEG/MEG using an adaptive LMS filter.

    A one-off :class:`~mne_rt.preprocessing.AdaptiveLMSFilter` on one chunk, starting
    from zero weights. To keep adapting across chunks, use the class.

    Parameters
    ----------
    data : ndarray, shape (n_channels, n_times)
        Input M/EEG data.
    ref_ch_idx : int, default 0
        Index of the reference (artifact) channel (e.g. Fp1, EOG).
    n_taps : int, default 5
        Number of tapped-delay filter coefficients.
    mu : float, default 0.05
        Normalised LMS step size, in ``(0, 1]``.
    sfreq : float | None, default None
        Sampling frequency, so the reference's running power averages over 5 s.
        Without it, over 5 samples, and steps between blinks are larger.

    Returns
    -------
    cleaned : ndarray, shape (n_channels, n_times)
        Artifact-attenuated data.
    """
    from mne_rt.preprocessing.lms import AdaptiveLMSFilter

    return AdaptiveLMSFilter(ref_ch_idx=ref_ch_idx, n_taps=n_taps, mu=mu, sfreq=sfreq).transform(
        data
    )


def _has_iclabel_backend() -> bool:
    """Whether an ICLabel backend (onnxruntime or PyTorch) is installed.

    Looked up with ``find_spec``, not imported: importing torch just to test
    for it would defeat the point, the same reason ``require_qt`` probes for
    a Qt binding instead of importing one.
    """
    return any(importlib.util.find_spec(name) is not None for name in ("onnxruntime", "torch"))


def _require_iclabel_backend() -> None:
    """Fail fast, with install instructions, when no ICLabel backend is present.

    ``mne-icalabel`` is a core dependency, but its classifier needs a backend
    at run time; mne-rt depends on onnxruntime for it (skipped only on Intel
    Macs with Python 3.14+, which have no onnxruntime wheel).  Checking here,
    before the expensive ICA fit, turns a broken or partial install (e.g.
    ``--no-deps``) into one clear instruction instead of a late ImportError
    from inside ICLabel.
    """
    if not _has_iclabel_backend():
        raise ImportError(
            "ICLabel needs a runtime backend: install onnxruntime or torch "
            "(e.g. `pip install onnxruntime`), then retry. mne-rt depends on "
            "onnxruntime, so this usually means a partial install."
        )


def create_blink_template(
    raw,
    max_iter=800,
    method="infomax",
    n_components=0.95,
    fit_params=None,
    random_state=0,
    iclabel_threshold=0.5,
):
    """Create a template for the eye-blink ICA component from raw EEG data.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw EEG data (already filtered and with a montage set).
    max_iter : int, default 800
        Maximum ICA fitting iterations.
    method : str, default "infomax"
        ICA algorithm (``"infomax"``, ``"fastica"``, ``"picard"``).
    n_components : int | float | None, default 0.95
        PCA dimensionality before ICA.  Float in (0, 1) → variance fraction.
        Falls back to ``5`` if the initial fit raises an exception.
    fit_params : dict | None, default None
        Extra solver arguments.  ``None`` uses ``{"extended": True}`` for
        infomax (recommended for biological signals).
    random_state : int | None, default 0
        Random seed for reproducibility.
    iclabel_threshold : float, default 0.5
        Minimum ICLabel ``"eye blink"`` probability required to accept a
        component as a blink source.

    Returns
    -------
    template_blink_comp : np.ndarray or None
        Spatial topography of the blink component (shape: n_channels,), or
        ``None`` if no component exceeds *iclabel_threshold*.

    Raises
    ------
    ImportError
        If neither onnxruntime nor PyTorch is installed (no ICLabel backend).
    """
    _require_iclabel_backend()
    _fit_params = fit_params if fit_params is not None else {"extended": True}

    ica = ICA(
        n_components=n_components,
        max_iter=max_iter,
        method=method,
        fit_params=_fit_params,
        random_state=random_state,
    )
    try:
        ica.fit(raw)
    except Exception:
        ica = ICA(
            n_components=5,
            max_iter=max_iter,
            method=method,
            fit_params=_fit_params,
            random_state=random_state,
        )
        ica.fit(raw)

    ic_dict = label_components(raw, ica, method="iclabel")
    ic_labels = ic_dict["labels"]
    ic_probs = ic_dict["y_pred_proba"]

    eye_indices = [
        i
        for i, lbl in enumerate(ic_labels)
        if lbl == "eye blink" and ic_probs[i] >= iclabel_threshold
    ]

    template_blink_comp = None
    if eye_indices:
        blink_idx = max(eye_indices, key=lambda i: ic_probs[i])
        template_blink_comp = ica.get_components()[:, blink_idx]

    return template_blink_comp
