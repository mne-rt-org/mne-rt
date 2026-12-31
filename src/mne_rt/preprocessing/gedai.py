"""GED-based blink removal, after GEDAI.

Solves a generalised eigenvalue problem for spatial filters, and removes the
components whose pattern matches a known artifact map, such as a blink
template. The published, per-window GEDAI is
:class:`~mne_rt.preprocessing.AdaptiveMultibandGEDAIDenoiser`, from the ``gedai`` package.
"""

from __future__ import annotations

from warnings import warn

import numpy as np
from scipy import linalg
from scipy.signal import sosfiltfilt

from mne_rt.tools.tools import butter_bandpass


class GEDAIDenoiser:
    """Artifact removal via Generalised Eigendecomposition-based Artifact Identification (GEDAI).

    Solves the generalised eigenvalue problem (GEP) ``C @ w = lambda * R @ w``
    where ``C`` is the signal covariance and ``R`` is a reference covariance.
    Two modes are supported:

    * **Leadfield mode** (recommended, true GEDAI):
      ``R = L @ L.T``, where ``L`` is the EEG forward/leadfield gain matrix.
      Because ``lambda = (w.T @ C @ w) / (w.T @ R @ w)``, components with
      *large* ``lambda`` carry sensor power that the brain's theoretical
      source model cannot explain and are treated as artifacts; components
      with *small* ``lambda`` are leadfield-aligned and are kept as brain
      signal. Use :meth:`fit_from_leadfield` to fit in this mode.

    * **Band-filter mode** (Cohen-style GED):
      ``C = R_band`` and ``R = R_broad`` (broadband EEG covariance,
      Tikhonov-regularised). Components with large ``lambda`` maximise the
      target-band-to-broadband ratio, while components with small ``lambda``
      capture broadband noise. Use :meth:`fit` or :meth:`fit_from_raw` for
      this mode.

    In both modes the unmixing matrix ``W`` (spatial filters) and activation
    patterns ``A = pinv(W.T)`` are stored after fitting. Denoising zeroes the
    selected artifact columns of ``A`` and reconstructs clean sensor data as
    ``x_hat = A_clean @ W.T @ x``.

    Parameters
    ----------
    n_channels : int
        Number of EEG/MEG channels.
    shrinkage : float, default 0.01
        Tikhonov regularisation strength applied to the reference covariance
        before solving the GEP.  Prevents ill-conditioning when the
        covariance matrix is rank-deficient.

    References
    ----------
    Ros, T., Férat, V., Huang, Y., et al. (2025). Return of the GEDAI:
    Unsupervised EEG Denoising based on Leadfield Filtering. *bioRxiv*.
    https://doi.org/10.1101/2025.10.04.680449

    Cohen, M. X. (2022). A tutorial on generalized eigendecomposition for
    denoising, contrast enhancement, and dimension reduction in multichannel
    electrophysiology. *NeuroImage*, 247, 118809.

    Examples
    --------
    Fitted on a baseline against the leadfield, then removing the components
    that look like a blink:

    >>> ged = GEDAIDenoiser(n_channels=64).fit_from_leadfield(baseline, leadfield)
    >>> artifacts, corrs = ged.find_artifact_components(template, threshold=0.7)
    >>> clean = ged.denoise(window, artifacts)
    """

    def __init__(self, n_channels: int, shrinkage: float = 0.01) -> None:
        self.n_channels = n_channels
        self.shrinkage = shrinkage

        self._W: np.ndarray | None = None  # spatial filters, shape (n_ch, n_ch)
        self._A: np.ndarray | None = None  # activation patterns = pinv(W.T)
        self._eigenvalues: np.ndarray | None = None
        self._reference_is_leadfield: bool = False

    # Fitting

    def fit(
        self,
        data_broadband: np.ndarray,
        data_band: np.ndarray,
    ) -> "GEDAIDenoiser":
        """Estimate spatial filters from baseline data (band-filter mode).

        Parameters
        ----------
        data_broadband : ndarray, shape (n_channels, n_samples)
            Broadband (or noise-reference) baseline data.
        data_band : ndarray, shape (n_channels, n_samples)
            Band-filtered baseline data (the signal of interest).

        Returns
        -------
        self
        """
        if data_broadband.shape[0] != self.n_channels:
            raise ValueError(f"Expected {self.n_channels} channels, got {data_broadband.shape[0]}")

        n_samples = data_broadband.shape[1]

        Xb = data_broadband - data_broadband.mean(axis=1, keepdims=True)
        Xs = data_band - data_band.mean(axis=1, keepdims=True)

        R_broad = (Xb @ Xb.T) / n_samples
        R_band = (Xs @ Xs.T) / n_samples

        # Regularise broadband covariance
        reg = self.shrinkage * np.trace(R_broad) / self.n_channels
        R_broad += reg * np.eye(self.n_channels)

        eigenvalues, W = linalg.eigh(R_band, R_broad)

        # Sort descending: largest λ = most band-specific
        order = np.argsort(eigenvalues)[::-1]
        self._eigenvalues = eigenvalues[order]
        self._W = W[:, order]
        self._A = np.linalg.pinv(self._W.T)
        self._reference_is_leadfield = False

        return self

    def fit_from_leadfield(
        self,
        data: np.ndarray,
        leadfield: np.ndarray,
    ) -> "GEDAIDenoiser":
        """Fit using the forward/leadfield matrix as the reference covariance.

        This is the **true GEDAI** mode described in Ros et al. (2025).
        The reference covariance is constructed as ``R = L @ L.T`` where
        ``L`` is the leadfield gain matrix. Because the GEP solves
        ``C @ w = lambda * R @ w``, components whose eigenvalues are *large*
        have excess sensor variance relative to the theoretical brain source
        model and are treated as artifacts; components with *small*
        eigenvalues are leadfield-aligned and are kept as brain signal.

        Parameters
        ----------
        data : ndarray, shape (n_channels, n_samples)
            Broadband baseline EEG/MEG recording.
        leadfield : ndarray, shape (n_channels, n_sources)
            Forward solution gain matrix ``L`` — the
            ``fwd['sol']['data']`` array from an MNE forward solution.

        Returns
        -------
        self
        """
        if data.shape[0] != self.n_channels:
            raise ValueError(f"Expected {self.n_channels} channels, got {data.shape[0]}")
        if leadfield.shape[0] != self.n_channels:
            raise ValueError(
                f"Leadfield row count ({leadfield.shape[0]}) must equal n_channels ({self.n_channels})"
            )

        n_samples = data.shape[1]
        Xb = data - data.mean(axis=1, keepdims=True)
        C = (Xb @ Xb.T) / n_samples

        # Leadfield-based reference: R = L @ L.T (normalised)
        R_lead = leadfield @ leadfield.T
        R_lead /= np.trace(R_lead) / self.n_channels  # scale to unit average power

        # Tikhonov regularisation
        reg = self.shrinkage * np.trace(R_lead) / self.n_channels
        R_lead += reg * np.eye(self.n_channels)

        eigenvalues, W = linalg.eigh(C, R_lead)

        # Descending order: largest λ = highest sensor-to-leadfield ratio = artifact
        order = np.argsort(eigenvalues)[::-1]
        self._eigenvalues = eigenvalues[order]
        self._W = W[:, order]
        self._A = np.linalg.pinv(self._W.T)
        self._reference_is_leadfield = True

        return self

    def fit_from_raw(
        self,
        data: np.ndarray,
        sfreq: float,
        band: tuple[float, float],
    ) -> "GEDAIDenoiser":
        """Convenience wrapper: bandpass-filter ``data`` internally then call ``fit``.

        Parameters
        ----------
        data : ndarray, shape (n_channels, n_samples)
            Baseline recording (broadband).
        sfreq : float
            Sampling frequency in Hz.
        band : (low, high)
            Target frequency band in Hz.

        Returns
        -------
        self
        """
        sos = butter_bandpass(band[0], band[1], sfreq, order=5)
        data_band = sosfiltfilt(sos, data)
        return self.fit(data, data_band)

    # Transform / reconstruct

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Project data into component space.

        Parameters
        ----------
        data : ndarray, shape (n_channels, n_samples)
            Sensor data, a row per channel.

        Returns
        -------
        components : ndarray, shape (n_channels, n_samples)
        """
        self._check_fitted()
        return self._W.T @ data

    def inverse_transform(self, components: np.ndarray) -> np.ndarray:
        """Reconstruct sensor-space data from components.

        Parameters
        ----------
        components : ndarray, shape (n_channels, n_samples)
            Component time courses, as :meth:`transform` gives them.

        Returns
        -------
        data : ndarray, shape (n_channels, n_samples)
        """
        self._check_fitted()
        return self._A @ components

    # Artifact identification and removal

    def find_artifact_components(
        self,
        template_map: np.ndarray,
        threshold: float = 0.7,
    ) -> tuple[list[int], np.ndarray]:
        """Identify artifact components by correlation with a spatial template.

        Parameters
        ----------
        template_map : ndarray, shape (n_channels,)
            Known topography of the artifact (e.g., blink, ECG).
        threshold : float, default 0.7
            A component is the artifact's when the absolute correlation of its
            activation pattern with the template is above this.

        Returns
        -------
        artifact_idx : list of int
            The artifact components, for :meth:`denoise`.
        corrs : ndarray, shape (n_channels,)
            Each component's correlation with the template.
        """
        self._check_fitted()
        corrs = np.array(
            [np.corrcoef(self._A[:, i], template_map)[0, 1] for i in range(self._A.shape[1])]
        )
        artifact_idx = np.where(np.abs(corrs) > threshold)[0].tolist()
        return artifact_idx, corrs

    def find_noise_components(self, n_noise: int = 1) -> list[int]:
        """Return indices of artifact/noise components according to the fitted mode.

        .. deprecated:: 1.4.0
           The components are chosen once, at calibration, so they miss
           artifacts that come later and remove brain activity (on simulated
           bursts, 93-100 % left and clean data changed by 18-45 %). Use
           :meth:`find_artifact_components` with an artifact map, or the
           per-window :class:`~mne_rt.preprocessing.AdaptiveMultibandGEDAIDenoiser`.

        In **leadfield mode** (:meth:`fit_from_leadfield`), eigenvalues measure
        the ratio of observed sensor variance to theoretical brain variance
        (``C @ w = lambda * R_lead @ w``), so components with the *largest*
        eigenvalues are artifact candidates, and the top ``n_noise`` components
        ``[0, ..., n_noise - 1]`` are returned.

        In **band-filter mode** (:meth:`fit` / :meth:`fit_from_raw`),
        components with the *smallest* eigenvalues capture the least
        band-specific activity and are returned as broadband noise candidates
        ``[n_channels - n_noise, ..., n_channels - 1]``.

        Parameters
        ----------
        n_noise : int, default 1
            Number of components to flag.

        Returns
        -------
        list of int
        """
        warn(
            "find_noise_components is deprecated: the components it picks are fixed at "
            "calibration, so they miss later artifacts and remove brain activity. Use "
            "find_artifact_components with an artifact map instead. It will be removed "
            "in a future release.",
            FutureWarning,
            stacklevel=2,
        )
        self._check_fitted()
        n_total = len(self._eigenvalues)
        n = max(0, min(int(n_noise), n_total))
        if self._reference_is_leadfield:
            return list(range(n))
        return list(range(n_total - n, n_total))

    def denoise(
        self,
        data: np.ndarray,
        artifact_idx: list[int],
    ) -> np.ndarray:
        """Suppress artifact components and reconstruct sensor data.

        Parameters
        ----------
        data : ndarray, shape (n_channels, n_samples)
            Sensor data to clean, a row per channel.
        artifact_idx : list of int
            Component indices to zero out.

        Returns
        -------
        data_clean : ndarray, shape (n_channels, n_samples)
        """
        components = self.transform(data)
        if artifact_idx:
            components[artifact_idx, :] = 0.0
        return self.inverse_transform(components)

    def update_and_denoise(
        self,
        data: np.ndarray,
        template_map: np.ndarray,
        threshold: float = 0.7,
    ) -> np.ndarray:
        """Identify blink/artifact components then denoise in one call.

        :meth:`find_artifact_components` then :meth:`denoise`. Unlike
        :meth:`~mne_rt.preprocessing.ORICA.update_and_denoise`, it does not update the
        model: the components are those of the last fit.

        Parameters
        ----------
        data : ndarray, shape (n_channels, n_samples)
            Sensor data to clean, a row per channel.
        template_map : ndarray, shape (n_channels,)
            Topography of the artifact; components whose activation pattern
            correlates with it above ``threshold`` are suppressed.
        threshold : float, default 0.7
            As for :meth:`find_artifact_components`.

        Returns
        -------
        data_clean : ndarray, shape (n_channels, n_samples)
        """
        artifact_idx, _ = self.find_artifact_components(template_map, threshold)
        return self.denoise(data, artifact_idx)

    # Properties

    @property
    def eigenvalues(self) -> np.ndarray:
        """Sorted eigenvalues (descending) from the GED."""
        self._check_fitted()
        return self._eigenvalues

    @property
    def spatial_filters(self) -> np.ndarray:
        """Spatial filters W, shape (n_channels, n_channels)."""
        self._check_fitted()
        return self._W

    @property
    def activation_patterns(self) -> np.ndarray:
        """Activation patterns A = pinv(W.T), shape (n_channels, n_channels)."""
        self._check_fitted()
        return self._A

    # Internal helpers

    def _check_fitted(self) -> None:
        if self._W is None:
            raise RuntimeError(
                "Call fit(), fit_from_raw(), or fit_from_leadfield() before using this method."
            )
