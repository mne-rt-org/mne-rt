"""Online Recursive ICA (ORICA) for real-time EEG artifact removal."""

from __future__ import annotations

import numpy as np

from mne_rt._logging import logger, verbose

_NONLINEARITIES = ("tanh", "pow3", "gauss")


class ORICA:
    """Online independent component analysis for EEG data.

    The data are whitened with an exponentially weighted covariance, and the
    unmixing matrix is learned by the extended-infomax natural gradient
    :footcite:p:`bell1995information`, which handles both super- and
    sub-Gaussian sources, followed by symmetric orthogonalisation. Fit it on a
    clean calibration recording with :meth:`fit`, then keep it adapting on new
    samples with :meth:`partial_fit`; components are removed with
    :meth:`denoise`.

    Parameters
    ----------
    n_channels : int
        Number of input EEG channels.
    learning_rate : float, default 0.03
        Step of each natural-gradient update of :meth:`partial_fit`, in
        ``(0, 1]``. Small, so that a model fitted with :meth:`fit` follows slow
        changes without losing what it learned.
    block_size : int, default 256
        Number of samples per update.
    online_whitening : bool, default True
        If True, whiten the data with their running covariance. If False, the
        input is assumed already whitened, and only its mean is removed.
    calibrate_pca : bool, default False
        If True, the whitening is estimated from the first data seen (the
        calibration recording given to :meth:`fit`, or the first
        :meth:`partial_fit` block) and then kept fixed.
    forgetfac : float, default 0.99
        Forgetting factor of the running mean and covariance, per block, in
        ``(0, 1]``. Values below 1 let the whitening follow slow changes.
    nonlinearity : str, default "tanh"
        Score function: ``"tanh"``, ``"pow3"`` or ``"gauss"``.
    random_state : int | None, default None
        Seed of the order in which :meth:`fit` visits the calibration data.
    n_components : int | float | None, default None
        Number of principal components kept before ICA: an int, or a float in
        ``(0, 1)`` for the fraction of variance they explain; ``None`` keeps
        all. ICA needs about ``20 * n**2`` samples to separate ``n`` sources,
        so with many channels and a short calibration fewer components
        separate better. Chosen when the model is first calibrated; with fewer
        than ``n_channels`` the whitening is then kept fixed, as
        ``calibrate_pca=True`` does.

    Attributes
    ----------
    n_samples_seen_ : int
        Samples learned from by :meth:`fit` and :meth:`partial_fit`.
    n_components_ : int | None
        Components kept, once calibrated (``n_kept`` in the shapes below).
    mixing_ : ndarray, shape (n_channels, n_kept)
        Sensor-space mixing matrix: column ``i`` is component ``i``'s map.

    Notes
    -----
    .. versionchanged:: 1.4.0
       The whitening starts from the data rather than the identity, the
       update is the extended-infomax rule, :meth:`fit` and ``n_components``
       were added, ``forgetfac`` defaults to 0.99 and ``learning_rate`` to
       0.03, and the mixing matrix (used by :meth:`find_blink_ic`) is in sensor
       space.

    References
    ----------
    .. footbibliography::

    Examples
    --------
    Fitted on a clean baseline, then removing the components that look like a
    blink (a scalp map such as :meth:`~mne_rt.RTStream.get_blink_template`
    gives):

    >>> orica = ORICA(n_channels=64, n_components=20).fit(baseline)  # (64, n_samples)
    >>> blinks, corrs = orica.find_blink_ic(template, threshold=0.7)
    >>> clean = orica.denoise(window, blinks)

    Online, learning from each window before cleaning it:

    >>> clean = orica.update_and_denoise(window, template)
    """

    def __init__(
        self,
        n_channels: int,
        learning_rate: float = 0.03,
        block_size: int = 256,
        online_whitening: bool = True,
        calibrate_pca: bool = False,
        forgetfac: float = 0.99,
        nonlinearity: str = "tanh",
        random_state: int | None = None,
        n_components: int | float | None = None,
    ) -> None:
        if int(n_channels) < 1:
            raise ValueError(f"n_channels must be at least 1, got {n_channels}.")
        if not 0 < learning_rate <= 1:
            raise ValueError(f"learning_rate must be in (0, 1], got {learning_rate}.")
        if int(block_size) < 2:
            raise ValueError(f"block_size must be at least 2, got {block_size}.")
        if not 0 < forgetfac <= 1:
            raise ValueError(f"forgetfac must be in (0, 1], got {forgetfac}.")
        if nonlinearity not in _NONLINEARITIES:
            raise ValueError(f"Unknown nonlinearity {nonlinearity!r}")
        if n_components is not None and not online_whitening:
            raise ValueError("n_components needs online_whitening=True.")
        if n_components is not None and not (
            (isinstance(n_components, float) and 0 < n_components < 1)
            or (isinstance(n_components, (int, np.integer)) and 1 <= n_components)
        ):
            raise ValueError(
                "n_components must be None, an int >= 1 or a float in (0, 1), "
                f"got {n_components!r}."
            )
        self.n_channels = int(n_channels)
        self.learning_rate = learning_rate
        self.block_size = int(block_size)
        self.online_whitening = online_whitening
        self.calibrate_pca = calibrate_pca
        self.forgetfac = forgetfac
        self.nonlinearity = nonlinearity
        self.random_state = random_state
        self.n_components = n_components
        self.n_components_: int | None = None

        self.W = np.eye(self.n_channels)
        self.mean_ = np.zeros((self.n_channels, 1))
        self.cov_ = np.eye(self.n_channels)
        self.whitening_ = np.eye(self.n_channels)
        self.whitening_inv_ = np.eye(self.n_channels)
        self._mixing_matrix: np.ndarray | None = None  # cached sensor-space mixing
        self._calibrated = False  # mean and covariance set from data
        self._sign_stat: np.ndarray | None = None  # running kurtosis-sign statistic
        self.n_samples_seen_ = 0
        self._pending = np.empty((self.n_channels, 0))  # samples short of a block

    # Nonlinearities

    def _nonlinear_func(self, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.nonlinearity == "tanh":
            gY = np.tanh(Y)
            gprime = 1.0 - gY**2
        elif self.nonlinearity == "pow3":
            gY = Y**3
            gprime = 3 * Y**2
        else:
            e = np.exp(-0.5 * Y**2)
            gY = Y * e
            gprime = (1 - Y**2) * e
        return gY, gprime

    # Whitening

    def _set_whitening(self) -> None:
        d, E = np.linalg.eigh(self.cov_)  # ascending
        d = np.maximum(d, max(float(d.max()), 1e-300) * 1e-12)
        if self.n_components_ is None:
            k = self.n_channels
            if isinstance(self.n_components, float):
                explained = np.cumsum(d[::-1]) / d.sum()
                k = int(np.searchsorted(explained, self.n_components) + 1)
            elif self.n_components is not None:
                k = int(self.n_components)
            self.n_components_ = min(k, self.n_channels)
            self.W = np.eye(self.n_components_)
        k = self.n_components_
        if k == self.n_channels:
            # Symmetric whitening: unchanged by the eigenvectors' signs, so it
            # can follow the data without disturbing W.
            self.whitening_ = (E / np.sqrt(d)) @ E.T
            self.whitening_inv_ = (E * np.sqrt(d)) @ E.T
        else:
            E, d = E[:, -k:], d[-k:]
            self.whitening_ = (E / np.sqrt(d)).T
            self.whitening_inv_ = E * np.sqrt(d)
        self._mixing_matrix = None

    def _update_whitening(self, X: np.ndarray) -> None:
        if not self.online_whitening:
            # Only the mean, so that inverse_transform adds back what _whiten removed.
            f = self.forgetfac if self._calibrated else 0.0
            self.mean_ = f * self.mean_ + (1 - f) * X.mean(axis=1, keepdims=True)
            self._calibrated = True
            return
        if not self._calibrated:
            self.mean_ = X.mean(axis=1, keepdims=True)
            Xc = X - self.mean_
            self.cov_ = Xc @ Xc.T / X.shape[1]
            self._calibrated = True
        elif self.calibrate_pca or self.n_components_ < self.n_channels:
            return
        else:
            f = self.forgetfac
            self.mean_ = f * self.mean_ + (1 - f) * X.mean(axis=1, keepdims=True)
            Xc = X - self.mean_
            self.cov_ = f * self.cov_ + (1 - f) * (Xc @ Xc.T / X.shape[1])
        self._set_whitening()

    def _whiten(self, X: np.ndarray, learning: bool = False) -> np.ndarray:
        if self.online_whitening:
            return self.whitening_ @ (X - self.mean_)
        # Learning removes each block's own mean, so that drift between blocks
        # is not taken for a source; transform removes the running mean, which
        # inverse_transform adds back.
        return X - (X.mean(axis=1, keepdims=True) if learning else self.mean_)

    # Fit

    def _step(self, Z: np.ndarray, running: bool, learning_rate: float) -> None:
        """One extended-infomax natural-gradient step on whitened data."""
        n = Z.shape[1]
        Y = self.W @ Z
        gY, gprime = self._nonlinear_func(Y)
        # Positive for super-Gaussian sources, negative for sub-Gaussian ones.
        stat = np.mean(gprime, axis=1) * np.mean(Y**2, axis=1) - np.mean(gY * Y, axis=1)
        if running:
            # A block may hold no blink: average, so its sign does not flip.
            if self._sign_stat is None:
                self._sign_stat = stat
            else:
                self._sign_stat = 0.9 * self._sign_stat + 0.1 * stat
            stat = self._sign_stat
        k = np.where(stat >= 0, 1.0, -1.0)
        grad = np.eye(len(self.W)) - (k[:, None] * gY) @ Y.T / n - Y @ Y.T / n
        W = self.W + learning_rate * grad @ self.W
        if not np.all(np.isfinite(W)):
            return
        u, _, vt = np.linalg.svd(W)  # whitened data: keep W orthogonal
        self.W = u @ vt
        self._mixing_matrix = None

    @verbose
    def fit(
        self, X: np.ndarray, n_epochs: int = 20, learning_rate: float = 0.1, verbose=None
    ) -> ORICA:
        """Fit on a calibration recording, such as a baseline.

        The whitening is estimated from all of ``X``, then the unmixing matrix
        is learned over ``n_epochs`` passes through it in shuffled blocks.

        Parameters
        ----------
        X : ndarray, shape (n_channels, n_samples)
            Calibration data: clean EEG, at least ``block_size`` samples.
        n_epochs : int, default 20
            Passes through the data.
        learning_rate : float, default 0.1
            Step of each update while fitting, in ``(0, 1]``.
        verbose : bool | str | None, default None
            Log level for the call; see :func:`mne_rt.set_log_level`.

        Returns
        -------
        self : ORICA
        """
        X = self._check(X)
        if not 0 < learning_rate <= 1:
            raise ValueError(f"learning_rate must be in (0, 1], got {learning_rate}.")
        if X.shape[1] < self.block_size:
            raise ValueError(
                f"fit needs at least block_size ({self.block_size}) samples, got {X.shape[1]}."
            )
        self._calibrated = False
        self._sign_stat = None
        self._pending = np.empty((self.n_channels, 0))
        self.n_components_ = None
        self.W = np.eye(self.n_channels)
        self._update_whitening(X)
        self.n_samples_seen_ = X.shape[1]
        Z = self._whiten(X, learning=True)
        rng = np.random.default_rng(self.random_state)
        for _ in range(int(n_epochs)):
            order = rng.permutation(Z.shape[1])
            for start in range(0, Z.shape[1] - self.block_size + 1, self.block_size):
                self._step(
                    Z[:, order[start : start + self.block_size]],
                    running=False,
                    learning_rate=learning_rate,
                )
        logger.info("ORICA fitted: %d components from %d samples.", self.W.shape[0], X.shape[1])
        return self

    def partial_fit(self, X: np.ndarray) -> ORICA:
        """Update the whitening and the unmixing matrix with new samples.

        Parameters
        ----------
        X : ndarray, shape (n_channels, n_samples)
            New EEG samples. They are learned from in blocks of ``block_size``,
            so the steps do not depend on how often this is called: samples
            short of a block wait for the next call.

        Returns
        -------
        self : ORICA
        """
        X = np.concatenate([self._pending, self._check(X)], axis=1)
        n_full = X.shape[1] - X.shape[1] % self.block_size
        self._pending = X[:, n_full:].copy()
        for start in range(0, n_full, self.block_size):
            block = X[:, start : start + self.block_size]
            if not np.all(np.isfinite(block)):
                continue
            self._update_whitening(block)
            self._step(
                self._whiten(block, learning=True), running=True, learning_rate=self.learning_rate
            )
            self.n_samples_seen_ += block.shape[1]
        return self

    # Transform / reconstruct

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project data to source space without updating the model.

        Parameters
        ----------
        X : ndarray, shape (n_channels, n_samples)
            EEG samples, a row per channel.

        Returns
        -------
        S : ndarray, shape (n_kept, n_samples)
        """
        return self.W @ self._whiten(self._check(X))

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit on X and return estimated sources.

        Equivalent to ``fit(X)`` followed by ``transform(X)``.

        Parameters
        ----------
        X : ndarray, shape (n_channels, n_samples)
            Calibration data, as :meth:`fit` takes it.

        Returns
        -------
        S : ndarray, shape (n_kept, n_samples)
            The sources of ``X``.
        """
        return self.fit(X).transform(X)

    def inverse_transform(self, S: np.ndarray) -> np.ndarray:
        """Reconstruct sensor-space data from source signals.

        Parameters
        ----------
        S : ndarray, shape (n_kept, n_samples)
            Source signals to reconstruct.

        Returns
        -------
        X_rec : ndarray, shape (n_channels, n_samples)
        """
        return self._get_mixing_matrix() @ S + self.mean_

    # Artifact identification and removal

    def find_blink_ic(
        self, template_map: np.ndarray, threshold: float = 0.7
    ) -> tuple[list[int], np.ndarray]:
        """Identify ICs corresponding to blinks by template correlation.

        Parameters
        ----------
        template_map : ndarray, shape (n_channels,)
            Spatial topography of a typical blink, in sensor space.
        threshold : float, default 0.7
            A component is a blink's when the absolute correlation of its map
            with the template is above this.

        Returns
        -------
        blink_idx : list of int
            The blink components, for :meth:`denoise`.
        corrs : ndarray, shape (n_kept,)
            Correlation of each component's sensor map with the template.
        """
        template = np.asarray(template_map, dtype=float).ravel()
        if template.size != self.n_channels:
            raise ValueError(
                f"template_map has {template.size} values for {self.n_channels} channels."
            )
        A = self._get_mixing_matrix()
        A = A - A.mean(axis=0)
        t = template - template.mean()
        denom = np.linalg.norm(A, axis=0) * np.linalg.norm(t)
        corrs = (t @ A) / np.where(denom > 0, denom, np.inf)
        blink_idx = np.where(np.abs(corrs) > threshold)[0].tolist()
        return blink_idx, corrs

    def denoise(self, X: np.ndarray, artifact_idx: list[int]) -> np.ndarray:
        """Remove specific ICs from sensor data.

        Parameters
        ----------
        X : ndarray, shape (n_channels, n_samples)
            The EEG to clean, a row per channel.
        artifact_idx : list of int
            Component indices to suppress.

        Returns
        -------
        X_clean : ndarray, shape (n_channels, n_samples)
        """
        X = self._check(X)
        if not len(artifact_idx):
            return X.copy()
        idx = list(artifact_idx)
        # The whole component, its mean included: a blink's mean is the blink's.
        S = self.W[idx] @ (self.whitening_ @ X if self.online_whitening else X)
        return X - self._get_mixing_matrix()[:, idx] @ S

    def update_and_denoise(
        self,
        X: np.ndarray,
        template_map: np.ndarray,
        threshold: float = 0.7,
    ) -> np.ndarray:
        """Fit one block, detect blinks by template, and return cleaned data.

        :meth:`partial_fit`, :meth:`find_blink_ic` and :meth:`denoise` in turn.

        Parameters
        ----------
        X : ndarray, shape (n_channels, n_samples)
            New EEG samples, learned from, then cleaned.
        template_map : ndarray, shape (n_channels,)
            Spatial topography of a typical blink, in sensor space.
        threshold : float, default 0.7
            As for :meth:`find_blink_ic`.

        Returns
        -------
        X_clean : ndarray, shape (n_channels, n_samples)
        """
        self.partial_fit(X)
        blink_idx, _ = self.find_blink_ic(template_map, threshold)
        return self.denoise(X, blink_idx)

    @property
    def mixing_(self) -> np.ndarray:
        """Sensor-space mixing matrix: column ``i`` is component ``i``'s map."""
        return self._get_mixing_matrix()

    # Internal helpers

    def _check(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] != self.n_channels:
            raise ValueError(f"Expected {self.n_channels} channels, got {X.shape[0]}")
        return X

    def _get_mixing_matrix(self) -> np.ndarray:
        """Return the sensor-space mixing matrix, each column a component's map."""
        if self._mixing_matrix is None:
            W_inv = np.linalg.pinv(self.W)
            self._mixing_matrix = self.whitening_inv_ @ W_inv if self.online_whitening else W_inv
        return self._mixing_matrix
