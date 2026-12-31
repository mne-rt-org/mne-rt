"""Tests for mne_rt._graph."""

import numpy as np
import pytest

from mne_rt._graph import log_degree_barrier, weight_to_degree_map

# weight_to_degree_map


def test_weight_to_degree_map_shapes():
    """With all edge weights = 1, every node's degree equals n_nodes - 1 (a
    fully-connected unweighted graph); the adjoint maps back to the edges."""
    n_nodes = 5
    n_edges = n_nodes * (n_nodes - 1) // 2
    k, kt = weight_to_degree_map(n_nodes)
    d = k(np.ones(n_edges))
    assert d.shape == (n_nodes,)
    np.testing.assert_allclose(d, np.full(n_nodes, n_nodes - 1))
    assert kt(d).shape == (n_edges,)


# log_degree_barrier (2-node analytic fast path — no pyunlocbox needed)


def test_log_degree_barrier_two_node_shape():
    """A symmetric, non-negative 2 x 2 adjacency with a zero diagonal."""
    signals = np.array([[0.0, 1.0, 2.0], [1.0, 1.0, 1.0]])
    mat = log_degree_barrier(signals, dist_type="euclidean", alpha=1.0, beta=0.1)
    assert mat.shape == (2, 2)
    assert mat[0, 0] == 0.0 and mat[1, 1] == 0.0
    assert mat[0, 1] == pytest.approx(mat[1, 0])
    assert np.all(mat >= 0.0)
