"""record_main's viewer table: what each viewer is fed, and closing them."""

import gc
import logging
import queue
import weakref

import pytest

from mne_rt import _viewers
from mne_rt._viewers import _KINDS, _TILE_ORDER, _Feed, _Viewers


class _Viewer:
    def __init__(self, fail=False):
        self.pushed, self.fail, self.closed_ = [], fail, False

    def push(self, *item):
        if self.fail:
            raise RuntimeError("drawing failed")
        self.pushed.append(item)

    def close(self):
        self.closed_ = True


def _feed(key, viewer, items):
    kind = next(k for k in _KINDS if k.key == key)
    feed = _Feed(kind, viewer, queue.Queue(maxsize=kind.queue_size))
    for x in items:
        feed.queue.put_nowait(x)
    return feed


def test_every_kind_is_tiled_and_every_fed_one_has_a_timer_and_a_pump():
    assert sorted(_TILE_ORDER) == sorted(k.key for k in _KINDS)
    for kind in _KINDS:
        if kind.queue_size:
            assert kind.interval_ms > 0 and kind.pump is not None and kind.failure


@pytest.mark.parametrize(
    "key, items, pushed",
    [
        ("topo", ["a", "b"], [("b",)]),  # the newest only
        ("psd", ["a", "b"], [("b",)]),
        ("raw", ["a", "b"], [("a",), ("b",)]),  # every chunk, in order
        ("connectivity", ["a", "b"], [("a",), ("b",)]),
        ("spectrogram", [("w1", 1.0), ("w2", 2.0)], [("w1", 1.0), ("w2", 2.0)]),  # a column each
    ],
)
def test_a_pump_pushes_what_its_viewer_draws(key, items, pushed):
    viewer = _Viewer()
    feed = _feed(key, viewer, items)
    feed.pump()
    assert viewer.pushed == pushed and feed.queue.empty()


def test_a_failing_pump_warns_once(caplog):
    feed = _feed("topo", _Viewer(fail=True), [])
    logging.getLogger("mne_rt").addHandler(caplog.handler)  # it does not propagate
    try:
        for _ in range(3):
            feed.queue.put_nowait("a")
            feed.pump()
    finally:
        logging.getLogger("mne_rt").removeHandler(caplog.handler)
    assert [r.getMessage() for r in caplog.records] == ["Topomap viewer update failed."]


def test_a_headless_run_has_no_queues_and_tiles_nothing():
    viewers = _Viewers()
    assert viewers.queue("raw") is None and viewers.get("nf") is None
    assert viewers.tiled() == [None] * len(_TILE_ORDER)
    viewers.flush(), viewers.stop(), viewers.close()  # nothing to do, and no error


def test_open_opens_only_the_chosen_and_close_closes_them(monkeypatch):
    opened = {}

    def _opener(key):
        def _open(viz, context):
            opened[key] = _Viewer()
            return opened[key]

        return _open

    kinds = tuple(k.__class__(**{**k.__dict__, "open": _opener(k.key)}) for k in _KINDS)
    monkeypatch.setattr(_viewers, "_KINDS", kinds)
    monkeypatch.setattr(_viewers, "_BY_KEY", {k.key: k for k in kinds})
    viewers = _Viewers.open(None, None, ["raw", "nf"])
    assert list(opened) == ["nf", "raw"]  # in the table's order
    assert viewers.queue("raw").maxsize == 4 and viewers.queue("nf") is None
    assert viewers.tiled()[0] is opened["nf"]
    viewers.close()
    assert all(v.closed_ for v in opened.values()) and viewers.get("nf") is None


def test_a_viewer_that_fails_to_open_leaves_the_others_closed_and_unreferenced(monkeypatch):
    """The traceback outlives record_main; a window it kept would be freed later,
    in another event loop or on another thread, which crashes Qt."""
    opened = []

    def _open(viz, context):
        if opened:
            raise RuntimeError("no surface")
        opened.append(_Viewer())
        return opened[0]

    kinds = tuple(k.__class__(**{**k.__dict__, "open": _open}) for k in _KINDS)
    monkeypatch.setattr(_viewers, "_KINDS", kinds)
    monkeypatch.setattr(_viewers, "_BY_KEY", {k.key: k for k in kinds})
    with pytest.raises(RuntimeError, match="no surface") as excinfo:
        _Viewers.open(None, None, ["nf", "topo"])
    first = weakref.ref(opened.pop())
    gc.collect()
    assert excinfo.value is not None  # the traceback is still held here
    assert first() is None
