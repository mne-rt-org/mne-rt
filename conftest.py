"""Test-session defaults, set before pytest imports anything from mne_rt.

At the repository root, not in the package: pytest loads it before
src/mne_rt/conftest.py, whose import runs mne_rt/__init__.py, which already
imports matplotlib and Qt. Set from there, these defaults came too late.
"""

import os
import sys

# The suite runs without a display.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

# CI sets this on Linux: a crash in Qt or another C extension shows Python's
# stack only. Each test process keeps a core, and the workflow prints its
# native stack after a failure.
if os.environ.get("MNE_RT_CORE_DUMPS") and sys.platform.startswith("linux"):
    import resource

    # Capped: a worker with Qt, numba and MNE loaded is 1-2 GB, and several
    # crashes must not fill the runner's disk and fail the tests after them.
    _, _hard = resource.getrlimit(resource.RLIMIT_CORE)
    _cap = 3 * 1024**3
    _soft = _cap if _hard == resource.RLIM_INFINITY else min(_cap, _hard)
    resource.setrlimit(resource.RLIMIT_CORE, (_soft, _hard))
