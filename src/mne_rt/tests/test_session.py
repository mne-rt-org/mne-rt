"""The per-run state record_main keeps in one object."""

from mne_rt._session import _Session


def _session_with_windows(n):
    sess = _Session(nf_data={"a": []}, reward_data={"a": []})
    for i in range(n):
        sess.win_onsets.append(float(i))
        sess.nf_data["a"].append(i)
        sess.reward_data["a"].append(i % 2)
        sess.n_total_windows += 1
    return sess


def test_rollback_drops_the_half_written_window():
    sess = _session_with_windows(3)
    sess.commit()
    sess.win_onsets.append(3.0)  # a window that fails before its counter moves
    sess.nf_data["a"].append(3)
    sess.n_gated += 1
    with sess.commit_lock:
        sess.rollback()
    assert sess.win_onsets == [0.0, 1.0, 2.0]
    assert sess.nf_data["a"] == [0, 1, 2]
    assert (sess.n_total_windows, sess.n_gated) == (3, 0)


def test_cut_copies_up_to_the_snapshot_and_leaves_the_session_alone():
    sess = _session_with_windows(2)
    snap = sess.snapshot()
    sess.win_onsets.append(2.0)  # the thread may still append
    sess.nf_data["a"].append(2)
    sess.n_total_windows += 1
    fin = sess.cut(snap)
    assert fin.win_onsets == [0.0, 1.0] and fin.nf_data == {"a": [0, 1]}
    assert fin.n_total_windows == 2
    assert fin.win_onsets is not sess.win_onsets
    assert sess.win_onsets == [0.0, 1.0, 2.0] and sess.n_total_windows == 3


def test_rollback_puts_back_the_protocols_that_judged_the_window():
    from mne_rt.protocols import ThresholdProtocol

    class Custom:
        def evaluate(self, value):
            return value > 0, 1.0

    builtin, custom = ThresholdProtocol(threshold=0.0, adaptive=True), Custom()
    sess = _Session()
    builtin.evaluate(1.0)
    sess.commit()
    for p in (builtin, custom, builtin):  # noted once each
        sess.note_protocol(p)
        p.evaluate(5.0)
    with sess.commit_lock:
        kept = sess.rollback()
    assert builtin._n_evaluated == 1 and list(builtin._values_history) == [1.0]
    assert kept == [custom] and sess.protocol_undo == {}


def test_a_whole_window_forgets_the_protocols_state():
    from mne_rt.protocols import ThresholdProtocol

    proto = ThresholdProtocol(threshold=0.0)
    sess = _Session()
    sess.note_protocol(proto)
    proto.evaluate(1.0)
    sess.commit()
    with sess.commit_lock:
        sess.rollback()
    assert proto._n_evaluated == 1  # the committed window stays


def test_rollback_puts_a_wrapped_protocol_noted_on_its_own_back_too():
    """One protocol judging for two modalities, once wrapped: noted second, after
    the wrapper had moved it, its own snapshot must not win."""
    from mne_rt.protocols import ShamProtocol, ThresholdProtocol

    inner = ThresholdProtocol(threshold=0.0, adaptive=True)
    sham = ShamProtocol(inner, rng_seed=0)
    sess = _Session()
    sess.commit()
    for p in (sham, inner):
        sess.note_protocol(p)
        p.evaluate(5.0)
    with sess.commit_lock:
        sess.rollback()
    assert inner._n_evaluated == 0 and sham.sham_log == []
