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
