"""Tests for the ORICA online ICA implementation."""

import numpy as np
import pytest

RNG = np.random.default_rng(0)
N_CH = 8
N_T = 256


@pytest.fixture()
def orica():
    from mne_rt.tools import ORICA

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
