"""Tests for the ORICA online ICA implementation."""

import numpy as np
import pytest

_SEED = 0
RNG = np.random.default_rng(_SEED)
N_CH = 8
N_T = 256


@pytest.fixture(autouse=True)
def _fresh_rng():
    """Each test draws from a generator of its own, seeded the same, so its
    data does not depend on which tests ran before it."""
    global RNG
    RNG = np.random.default_rng(_SEED)


@pytest.fixture()
def orica():
    from mne_rt.preprocessing import ORICA

    o = ORICA(
        n_channels=N_CH,
        block_size=64,
        learning_rate=0.01,
        online_whitening=True,
    )
    return o


def test_orica_after_a_partial_fit(orica):
    """One partial fit: its unmixing and mixing matrices, the round trip
    through the sources, denoising and finding a blink component."""
    data = RNG.standard_normal((N_CH, N_T))
    orica.partial_fit(data)
    assert orica.W is not None
    assert orica.W.shape == (N_CH, N_CH)
    assert orica._get_mixing_matrix().shape == (N_CH, N_CH)

    S = orica.transform(data)
    assert S.shape == (N_CH, N_T)
    assert orica.inverse_transform(S).shape == data.shape
    # Real-time chunks are often float32.
    data32 = data.astype(np.float32)
    assert orica.inverse_transform(orica.transform(data32)).shape == data32.shape
    assert orica.denoise(data, artifact_idx=[0]).shape == data.shape

    idxs, corrs = orica.find_blink_ic(RNG.standard_normal(N_CH), threshold=0.1)
    assert isinstance(idxs, (list, np.ndarray))


def _blinks(n_ch=8, seed=0, dur=60.0, sfreq=256.0):
    """Mixed brain sources (half super-, half sub-Gaussian) plus blinks with a
    frontal map; returns the brain part, the blink part and the blink map."""
    rng = np.random.default_rng(seed)
    n = int(dur * sfreq)
    t = np.arange(n) / sfreq
    k = n_ch - 1
    src = rng.laplace(size=(k, n))
    freqs = rng.uniform(5, 20, (k // 2, 1))
    src[: k // 2] = np.sin(2 * np.pi * freqs * t) * rng.uniform(0.5, 1.5, (k // 2, n))
    brain = 10e-6 * rng.standard_normal((n_ch, k)) @ src / np.sqrt(k)
    blink = sum(np.exp(-0.5 * ((t - on) / 0.08) ** 2) for on in np.arange(1, dur, 2.7))
    topo = np.exp(-np.arange(n_ch) / 2.0)
    return brain, 150e-6 * np.outer(topo, blink), topo


def _left(out, brain, art):
    """Share of the blink left after cleaning, with each channel's mean removed."""

    def dm(a):
        return a - a.mean(axis=1, keepdims=True)

    return np.linalg.norm(dm(out - brain)) / np.linalg.norm(dm(art))


@pytest.mark.parametrize("scale", [1.0, 1e6], ids=["volts", "microvolts"])
def test_fit_finds_and_removes_the_blink(scale):
    """Regression: the whitening started from the identity and, with the default
    forgetfac=1, never left it, the update was not an ICA rule, and the blink
    template was compared with maps in whitened space: no blink was found."""
    from mne_rt.preprocessing import ORICA

    brain, art, topo = _blinks()
    X = (brain + art) * scale
    nb = 20 * 256
    orica = ORICA(n_channels=8, random_state=0).fit(X[:, :nb])
    idx, corrs = orica.find_blink_ic(topo, threshold=0.7)
    assert len(idx) == 1 and abs(corrs[idx[0]]) > 0.95, corrs
    out = orica.denoise(X[:, nb:], idx) / scale
    assert _left(out, brain[:, nb:], art[:, nb:]) < 0.15


def test_partial_fit_keeps_removing_the_blink_online():
    from mne_rt.preprocessing import ORICA

    brain, art, topo = _blinks(dur=90.0)
    X = brain + art
    nb = 20 * 256
    orica = ORICA(n_channels=8, random_state=0).fit(X[:, :nb])
    outs = []
    for start in range(nb, X.shape[1], 128):
        block = X[:, start : start + 128]
        orica.partial_fit(block)
        outs.append(orica.denoise(block, orica.find_blink_ic(topo, 0.7)[0]))
    assert _left(np.hstack(outs), brain[:, nb:], art[:, nb:]) < 0.15
    assert orica.n_samples_seen_ == X.shape[1]


def test_whitening_starts_from_the_data():
    from mne_rt.preprocessing import ORICA

    X = 1e-5 * RNG.standard_normal((N_CH, 1024))
    orica = ORICA(n_channels=N_CH).partial_fit(X)
    Z = orica.whitening_ @ (X - orica.mean_)
    np.testing.assert_allclose(np.cov(Z, bias=True), np.eye(N_CH), atol=0.2)


def test_non_finite_blocks_are_skipped():
    from mne_rt.preprocessing import ORICA

    X = RNG.standard_normal((N_CH, 512))
    orica = ORICA(n_channels=N_CH, block_size=256).fit(X)
    bad = X.copy()
    bad[0, 10] = np.nan
    orica.partial_fit(bad[:, :256])
    assert np.all(np.isfinite(orica.W)) and orica.n_samples_seen_ == 512


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": 0.0},
        {"learning_rate": 1.5},
        {"forgetfac": 0.0},
        {"block_size": 1},
        {"nonlinearity": "logcosh"},
    ],
)
def test_invalid_arguments_raise(kwargs):
    from mne_rt.preprocessing import ORICA

    with pytest.raises(ValueError):
        ORICA(n_channels=N_CH, **kwargs)


def test_wrong_shapes_raise(orica):
    with pytest.raises(ValueError, match="at least block_size"):
        orica.fit(RNG.standard_normal((N_CH, 10)))
    orica.fit(RNG.standard_normal((N_CH, 256)))
    with pytest.raises(ValueError, match="values for"):
        orica.find_blink_ic(np.ones(N_CH + 1))
    with pytest.raises(ValueError, match="channels"):
        orica.partial_fit(RNG.standard_normal((N_CH + 1, 64)))


def test_fewer_components_still_find_the_blink():
    from mne_rt.preprocessing import ORICA

    brain, art, topo = _blinks()
    X = brain + art
    nb = 20 * 256
    orica = ORICA(n_channels=8, random_state=0, n_components=4).fit(X[:, :nb])
    assert orica.n_components_ == 4
    assert orica.mixing_.shape == (8, 4) and orica.transform(X[:, :10]).shape == (4, 10)
    idx, _ = orica.find_blink_ic(topo, threshold=0.9)
    assert len(idx) == 1
    out = orica.update_and_denoise(X[:, nb:], topo, threshold=0.9)
    assert _left(out, brain[:, nb:], art[:, nb:]) < 0.3


def test_n_components_as_a_fraction_of_variance():
    from mne_rt.preprocessing import ORICA

    scales = np.array([10.0, 5.0, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1])[:, None]
    X = scales * RNG.standard_normal((N_CH, 2048))
    assert ORICA(n_channels=N_CH, n_components=0.95).fit(X).n_components_ == 2
    with pytest.raises(ValueError, match="n_components"):
        ORICA(n_channels=N_CH, n_components=1.5)


def test_updates_do_not_depend_on_how_samples_arrive():
    """partial_fit learns in whole blocks, so chunks of any size give the same
    model, and a cold start does not whiten from a handful of samples."""
    from mne_rt.preprocessing import ORICA

    brain, art, _ = _blinks(dur=12.0)
    X = brain + art
    whole = ORICA(n_channels=8).partial_fit(X)
    pieces = ORICA(n_channels=8)
    for start in range(0, X.shape[1], 37):
        pieces.partial_fit(X[:, start : start + 37])
    assert whole.n_samples_seen_ == pieces.n_samples_seen_ == X.shape[1] // 256 * 256
    np.testing.assert_allclose(pieces.W, whole.W)
    assert ORICA(n_channels=8).partial_fit(X[:, :10]).n_samples_seen_ == 0


def test_round_trip_keeps_the_mean_without_online_whitening():
    from mne_rt.preprocessing import ORICA

    rng = np.random.default_rng(0)
    X = rng.standard_normal((4, 2000)) + np.array([[5.0], [-3.0], [1.0], [0.0]])
    orica = ORICA(n_channels=4, online_whitening=False, random_state=0).fit(X)
    np.testing.assert_allclose(orica.inverse_transform(orica.transform(X)), X, atol=1e-8)
