"""Tests for mne_rt._surface."""


def test_fsaverage_dir_is_the_subjects_dir_s(tmp_path, monkeypatch):
    """BrainPlot fetched and drew MNE's fsaverage, whatever subjects_fs_dir held."""
    from mne_rt import _surface as tools

    fetched = tmp_path / "mne_data" / "fsaverage"
    monkeypatch.setattr(tools, "fetch_fsaverage", lambda verbose=None: str(fetched))
    own = tmp_path / "subjects" / "fsaverage"
    (own / "surf").mkdir(parents=True)
    assert tools._fsaverage_dir(tmp_path / "subjects") == own
    assert tools._fsaverage_dir(str(tmp_path / "subjects")) == own
    assert tools._fsaverage_dir(own) == own  # fsaverage itself
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what Windows expands ~ from
    assert tools._fsaverage_dir("~/subjects") == own
    (tmp_path / "empty").mkdir()
    assert tools._fsaverage_dir(tmp_path / "empty") == fetched  # none there: MNE's
    assert tools._fsaverage_dir(None) == fetched
