"""Tests for save_as_bids: the minimal backend, and mne-bids where installed."""

import csv
import json
import sys
from pathlib import Path

import mne
import numpy as np
import pytest

from mne_rt.tools.bids_io import save_as_bids


@pytest.fixture(autouse=True)
def _minimal_backend(request, monkeypatch):
    """Hide mne-bids, so these test the minimal backend wherever they run."""
    if "real_mne_bids" not in request.fixturenames:
        monkeypatch.setitem(sys.modules, "mne_bids", None)


@pytest.fixture
def real_mne_bids():
    pytest.importorskip("pybv")
    return pytest.importorskip("mne_bids")


@pytest.fixture
def minimal_raw():
    sfreq = 256.0
    n_ch = 4
    n_s = int(sfreq * 2)
    data = np.zeros((n_ch, n_s))
    ch_names = ["Fz", "Cz", "Pz", "Oz"]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    return mne.io.RawArray(data, info, verbose=False)


@pytest.fixture
def nf_data():
    return {
        "alpha_power": [0.1, 0.2, 0.3],
        "theta_power": [0.05, 0.06, 0.07],
    }


# Files created


def test_creates_expected_files(tmp_path, minimal_raw, nf_data):
    out = save_as_bids(
        minimal_raw, nf_data, tmp_path, subject="01", session="nf", task="neurofeedback"
    )
    assert isinstance(out, Path)
    assert out == tmp_path  # the dataset's root
    assert (tmp_path / "dataset_description.json").exists()
    assert (tmp_path / "participants.tsv").exists()
    # Minimal backend: eeg .fif file
    fif = list(tmp_path.rglob("*_eeg.fif"))
    assert len(fif) == 1
    # Behavioural TSV
    tsv = list(tmp_path.rglob("*_beh.tsv"))
    assert len(tsv) == 1


@pytest.mark.parametrize("session", [None, "01"])
def test_a_session_gets_its_own_level(tmp_path, minimal_raw, nf_data, session):
    save_as_bids(minimal_raw, nf_data, tmp_path, subject="02", session=session)
    ses_dirs = list(tmp_path.rglob("ses-*"))
    assert [d.name for d in ses_dirs] == ([] if session is None else ["ses-01"])


# TSV content


def test_beh_tsv_columns(tmp_path, minimal_raw, nf_data):
    save_as_bids(minimal_raw, nf_data, tmp_path, subject="04", session="nf")
    tsv_path = next(tmp_path.rglob("*_beh.tsv"))
    with open(tsv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh, delimiter="\t"))
    assert set(rows[0]) == {"alpha_power", "theta_power"}
    assert len(rows) == 4  # 1 header + 3 data rows


def test_beh_tsv_na_for_missing_values(tmp_path, minimal_raw):
    """Shorter column should get n/a for missing rows."""
    nf = {"alpha_power": [0.1, 0.2, 0.3], "beta_power": [0.9]}  # different lengths
    save_as_bids(minimal_raw, nf, tmp_path, subject="06", session="nf")
    tsv_path = next(tmp_path.rglob("*_beh.tsv"))
    with open(tsv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        rows = list(reader)
    assert rows[1]["beta_power"] == "n/a"
    assert rows[2]["beta_power"] == "n/a"


# dataset_description.json


def test_dataset_description_content(tmp_path, minimal_raw, nf_data):
    save_as_bids(minimal_raw, nf_data, tmp_path, subject="07")
    desc = json.loads((tmp_path / "dataset_description.json").read_text())
    assert desc["BIDSVersion"] == "1.9.0"
    assert any(g["Name"] == "MNE-RT" for g in desc["GeneratedBy"])


# participants.tsv


def test_participants_tsv_lists_each_subject_once(tmp_path, minimal_raw, nf_data):
    for subject in ("08", "09", "09"):
        save_as_bids(minimal_raw, nf_data, tmp_path, subject=subject, overwrite=True)
    with open(tmp_path / "participants.tsv", newline="", encoding="utf-8") as fh:
        ids = [r["participant_id"] for r in csv.DictReader(fh, delimiter="\t")]
    assert ids == ["sub-08", "sub-09"]


def test_overwrite_false_keeps_an_existing_recording(tmp_path, minimal_raw, nf_data):
    save_as_bids(minimal_raw, nf_data, tmp_path, subject="10", session="nf")
    with pytest.raises(FileExistsError):
        save_as_bids(minimal_raw, nf_data, tmp_path, subject="10", session="nf", overwrite=False)
    save_as_bids(minimal_raw, nf_data, tmp_path, subject="10", session="nf", overwrite=True)


# empty nf_data


def test_empty_nf_data_skips_tsv(tmp_path, minimal_raw):
    save_as_bids(minimal_raw, {}, tmp_path, subject="13", session="nf")
    tsv_files = list(tmp_path.rglob("*_beh.tsv"))
    assert len(tsv_files) == 0


# Shared NF behavioural TSV writer


def test_write_nf_beh_tsv_without_windows_is_modality_only(tmp_path):
    """Back-compat guard: the pre-existing call shape must be unchanged."""
    from mne_rt.tools.bids_io import write_nf_beh_tsv

    path = write_nf_beh_tsv(
        tmp_path / "x_beh.tsv", nf_data={"sensor_power": [1.0, 2.0], "hjorth": [3.0, 4.0]}
    )
    lines = path.read_text().splitlines()
    assert lines[0].split("\t") == ["sensor_power", "hjorth"]
    assert lines[1].split("\t") == ["1", "3"]


def test_write_nf_beh_tsv_orders_and_pads(tmp_path):
    from mne_rt.tools.bids_io import write_nf_beh_tsv

    path = write_nf_beh_tsv(
        tmp_path / "y_beh.tsv",
        nf_data={"sensor_power": [1.0, 2.0, 3.0]},
        windows={"onset": [0.0, 0.5, 1.0], "duration": [1.0, 1.0, 1.0]},
        reward={"sensor_power": [0.0, 0.5], "hjorth": []},  # ragged + empty
        snr=[10.0, 11.0, 12.0],
    )
    lines = path.read_text().splitlines()
    assert lines[0].split("\t") == [
        "onset",
        "duration",
        "sensor_power",
        "reward_sensor_power",
        "snr_db",
    ]
    assert lines[3].split("\t")[3] == "n/a"  # ragged reward padded
    assert lines[1].split("\t")[0] == "0.000000"  # fixed-point onset


def test_write_nf_beh_tsv_sidecar(tmp_path):
    from mne_rt.tools.bids_io import write_nf_beh_tsv

    path = write_nf_beh_tsv(
        tmp_path / "z_beh.tsv",
        nf_data={"sensor_power": [1.0]},
        windows={"onset": [0.0], "duration": [1.0]},
        sidecar=True,
        meta={"sfreq_hz": 256.0},
    )
    side = json.loads(path.with_suffix(".json").read_text())
    assert side["onset"]["Units"] == "s"
    assert side["sfreq_hz"] == 256.0


def test_mne_bids_writes_brainvision_and_lists_the_subject(
    tmp_path, minimal_raw, nf_data, real_mne_bids
):
    """A live recording is in memory, so mne-bids must convert it (it refuses a
    preloaded raw by default), and BIDS-EEG takes BrainVision, not FIF."""
    save_as_bids(minimal_raw, nf_data, tmp_path, subject="01", session="nf", task="neurofeedback")

    assert len(list(tmp_path.rglob("*_eeg.vhdr"))) == 1
    assert not list(tmp_path.rglob("*_eeg.fif"))
    assert len(list(tmp_path.rglob("*_beh.tsv"))) == 1
    assert "sub-01" in (tmp_path / "participants.tsv").read_text()


def test_mne_bids_overwrite_true_succeeds(tmp_path, minimal_raw, nf_data, real_mne_bids):
    for _ in range(2):
        save_as_bids(minimal_raw, nf_data, tmp_path, subject="02", session="nf", overwrite=True)
    assert len(list(tmp_path.rglob("*_eeg.vhdr"))) == 1


def test_an_import_error_inside_mne_bids_is_not_hidden(
    tmp_path, minimal_raw, nf_data, real_mne_bids, monkeypatch
):
    """Only importing mne-bids may pick the fallback, not a writer it lacks."""
    from mne_rt.tools import bids_io

    def _missing_writer(**_):
        raise ImportError("pybv >= 0.7.3 is required")

    monkeypatch.setattr(bids_io, "_save_with_mne_bids", _missing_writer)
    with pytest.raises(ImportError, match="pybv"):
        save_as_bids(minimal_raw, nf_data, tmp_path, subject="03")
    assert not list(tmp_path.rglob("*_eeg.fif"))
