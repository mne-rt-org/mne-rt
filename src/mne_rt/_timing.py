"""Timing a call, for the delay each modality and step reports."""

import time
from functools import wraps


def timed(func):
    """Decorator to measure execution time of a function.

    Parameters
    ----------
    func : callable
            Function to be timed.

    Returns
    -------
    wrapper : callable
            Wrapped function that returns both the function's output
            and its execution time in seconds.

    Notes
    -----
    The decorated function returns a tuple ``(value, elapsed_time)``,
    where ``value`` is the original return value of the function,
    and ``elapsed_time`` is the runtime measured with
    :func:`time.perf_counter`.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        tic = time.perf_counter()
        value = func(*args, **kwargs)
        toc = time.perf_counter()
        return value, toc - tic

    return wrapper
