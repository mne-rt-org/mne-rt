"""Graph learning for the ``sensor_graph`` and ``source_graph`` modalities."""

import functools

import numpy as np
from scipy import sparse
from scipy.spatial.distance import pdist, squareform

try:
    from pyunlocbox import functions
    from pyunlocbox import solvers as _pux_solvers

    _pyunlocbox_available = True
except Exception:
    _pyunlocbox_available = False


def weight_to_degree_map(n_nodes):
    """
    Construct linear mappings between edge weights and node degrees.

    Given a graph with `n_nodes`, this function builds a sparse matrix
    that maps edge weights to node degrees and its transpose. The
    resulting linear operators are useful in graph optimization problems.

    Parameters
    ----------
    n_nodes : int
            Number of nodes in the graph.

    Returns
    -------
    k : callable
            Function mapping edge weights (1D array of length n_edges) to
            node degrees (1D array of length n_nodes).
    kt : callable
            Function mapping node degrees back to edge weights.

    Notes
    -----
    The number of edges is ``n_edges = n_nodes * (n_nodes - 1) / 2``.
    Internally, a sparse COO matrix of shape ``(n_nodes, n_edges)`` is
    constructed.
    """

    n_edges = n_nodes * (n_nodes - 1) // 2

    row_idx1 = np.repeat(np.arange(n_nodes - 1), np.arange(n_nodes - 1, 0, -1))
    row_idx2 = np.concatenate([np.arange(i + 1, n_nodes) for i in range(n_nodes - 1)])

    row_idx = np.concatenate((row_idx1, row_idx2))
    col_idx = np.concatenate((np.arange(n_edges), np.arange(n_edges)))
    vals = np.ones(len(row_idx))

    coo = sparse.coo_matrix((vals, (row_idx, col_idx)), shape=(n_nodes, n_edges))

    return lambda w: coo.dot(w), lambda d: coo.T.dot(d)


_log_degree_barrier_cache: dict = {}


@functools.lru_cache(maxsize=1)
def _mne_learn_graph():
    """MNE-Connectivity's learn_graph (0.10+), or None: looked up once, not per window."""
    try:
        from mne_connectivity import learn_graph
    except ImportError:
        return None
    return learn_graph


def learn_graph(signals, dist_type="sqeuclidean", alpha=1.0, beta=1.0):
    """Learn a graph over ``signals`` and scale it to its strongest edge.

    MNE-Connectivity's :func:`~mne_connectivity.learn_graph` (Kalofolias
    2016) from mne-connectivity 0.10; with an older one, mne-rt's own
    :func:`log_degree_barrier`, which scales its distances the same way, so the
    two give the same graph to within solver tolerance. Ours goes once 0.10 is
    released and required.

    Parameters
    ----------
    signals : ndarray, shape (n_nodes, n_times)
        One row per node (channel or ROI time course).
    dist_type : str
        Distance metric for :func:`scipy.spatial.distance.pdist`.
    alpha, beta : float
        The log-degree barrier and the edge-weight penalty.

    Returns
    -------
    graph : ndarray, shape (n_nodes, n_nodes)
        Symmetric, non-negative, zero diagonal, the strongest edge 1. All NaN
        when ``signals`` are not all finite: a window of bad data is no graph,
        not one with zero weights.
    """
    n = signals.shape[0]
    if not np.all(np.isfinite(signals)):
        return np.full((n, n), np.nan)
    mne_learn_graph = _mne_learn_graph()
    if mne_learn_graph is None:
        return log_degree_barrier(signals, dist_type=dist_type, alpha=alpha, beta=beta)
    con = mne_learn_graph(
        signals, alpha=alpha, beta=beta, metric=dist_type, max_iter=10000, verbose=False
    )
    graph = np.asarray(con.get_data(output="dense"), dtype=float).reshape(n, n)
    top = graph.max()
    return graph / top if top > 0 else graph


def log_degree_barrier(
    signals,
    dist_type,
    alpha,
    beta,
    step=0.5,
    max_iter=10000,
    rtol=1.0e-5,
    w0=None,
    normalize=True,
    cache_key=None,
):
    """
    Graph learning with a log-barrier degree constraint.

    Builds a weighted graph from smooth signals by solving::

        min_w  2 <w, z> - α Σ log(k(w)) + β ||w||²

    Parameters
    ----------
    signals : array of shape (n_nodes, n_samples)
            Input data (node-wise signals).
    dist_type : str
            Distance metric (passed to ``scipy.spatial.distance.pdist``).
    alpha : float
            Weight of the log-barrier degree penalty.
    beta : float
            Weight of the L2 regularization term.
    step : float
            Initial step size for the optimization.
    w0 : array or None
            Initial edge weights. ``None`` uses zeros (or the cached warm-start).
    max_iter : int
            Maximum iterations for the solver.
    rtol : float
            Relative tolerance for convergence.
    normalize : bool
            If True, normalize the returned adjacency matrix to [0, 1].
    cache_key : hashable or None
            When not None, the previous solution for this key is used as
            warm-start and updated in-place after each call.

    Returns
    -------
    graph_matrix : ndarray of shape (n_nodes, n_nodes)
            Learned (normalized) adjacency matrix.
    """
    n_nodes = signals.shape[0]

    # Fast path for 2-node case: analytic solution of the scalar problem
    # min_w 2wz - alpha*log(w) + beta*w^2, w >= 0
    # derivative: 2z - alpha/w + 2*beta*w = 0  →  2*beta*w^2 + 2z*w - alpha = 0
    if n_nodes == 2:
        z = pdist(signals, dist_type)
        z_norm = z[0] / (np.max(z) + 1e-12)
        if beta > 0:
            disc = 4 * z_norm**2 + 8 * beta * alpha
            w_opt = (-2 * z_norm + np.sqrt(max(disc, 0))) / (4 * beta)
        else:
            w_opt = alpha / (2 * z_norm + 1e-12)
        w_opt = max(w_opt, 0.0)
        mat = np.array([[0.0, w_opt], [w_opt, 0.0]])
        if normalize and w_opt > 0:
            mat /= w_opt
        return mat

    # General case
    z = pdist(signals, dist_type)
    # By the mean distance, as MNE-Connectivity's learn_graph scales them.
    z_mean = np.mean(z)
    if z_mean > 0:
        z = z / z_mean

    # Warm-starting from cache
    if w0 is None:
        w0 = _log_degree_barrier_cache.get(cache_key, np.zeros_like(z))

    k, kt = weight_to_degree_map(n_nodes)
    norm_k = np.sqrt(2 * (n_nodes - 1))

    if not _pyunlocbox_available:
        raise ImportError(
            "pyunlocbox is required for sensor_graph / source_graph modalities. "
            "Install it with: pip install pyunlocbox"
        )

    f1 = functions.func()
    f1._eval = lambda w: 2 * np.dot(w, z)
    f1._prox = lambda w, gamma: np.maximum(0, w - 2 * gamma * z)

    f2 = functions.func()
    # A function of the node degrees d = k(w), as its prox is: the solver passes
    # k(w) already.
    f2._eval = lambda d: -alpha * np.sum(np.log(np.maximum(np.finfo(float).eps, d)))
    f2._prox = lambda d, gamma: np.maximum(0, 0.5 * (d + np.sqrt(d**2 + 4 * alpha * gamma)))

    f3 = functions.func()
    f3._eval = lambda w: beta * np.sum(w**2)
    f3._grad = lambda w: 2 * beta * w
    lipg = 2 * beta

    stepsize = step / (1 + lipg + norm_k)
    solver = _pux_solvers.mlfbf(L=k, Lt=kt, step=stepsize)
    problem = _pux_solvers.solve(
        [f1, f2, f3],
        x0=w0.copy(),
        solver=solver,
        maxit=max_iter,
        rtol=rtol,
        verbosity="NONE",
    )
    sol = problem["sol"]

    if cache_key is not None:
        _log_degree_barrier_cache[cache_key] = sol.copy()

    # Weights are non-negative; the solver's last iterate is not projected back
    # onto that constraint and can come out slightly below 0.
    mat = squareform(np.maximum(sol, 0.0))
    if normalize:
        m = mat.max()
        if m > 0:
            mat = mat / m

    return mat
