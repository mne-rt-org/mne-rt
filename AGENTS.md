# AGENTS.md

Guidance for AI coding agents working in this repository. Humans: see
[CONTRIBUTING.md](CONTRIBUTING.md), which this file builds on and never
overrides. Where the two differ, CONTRIBUTING.md is right and this file is out
of date.

MNE-RT is a real-time M/EEG library for closed-loop neurofeedback and BCI,
built on MNE-Python and MNE-LSL. Sessions run on people: a change to signal
processing, timing or feedback needs a human who understands it. Read the
**Policy on AI assistance** in CONTRIBUTING.md before preparing a change, and
leave the pull request's AI-assistance disclosure to the human who submits it.

## Setup and commands

```bash
pip install -e ".[dev,lint,pyqt6]"          # Python >= 3.11

pre-commit run --all-files                  # ruff check + format, file checks, zizmor
pytest -n auto --dist loadfile -m "not real_time and not slow"   # the bulk, in parallel
pytest -m real_time                         # timing tests, alone: other workers skew them
pytest src/mne_rt/viz/tests/test_raw_plot.py -k scale   # one file or test while iterating

cd docs && MNE_RT_PLOT_GALLERY=0 make html SPHINXOPTS="-j auto -W"   # docs, as a PR builds them
```

`slow` tests need FreeSurfer's fsaverage (about 700 MB, fetched on first use).
Tests run headless: the root `conftest.py` sets `QT_QPA_PLATFORM=offscreen`.

## Where things are

| Path | What |
|---|---|
| `src/mne_rt/rt_stream.py` | `RTStream`: connection, baseline, the real-time loop (`record_main`) |
| `src/mne_rt/_acquisition.py`, `_session.py` | `record_main`'s acquisition thread, and the per-run state it writes |
| `src/mne_rt/_viewers.py` | the windows `record_main` opens: one `_Kind` each in `_KINDS` (opening, queue, timer, closing) |
| `src/mne_rt/_saving.py`, `_report.py` | `RTStream.save`, `load_nf_data` and `create_report`, as mixins |
| `src/mne_rt/_modality.py` | the `Modality` contract the loop runs (`needs`, `prepare`, a window), its registry, and the deprecated adapter for `_<name>` methods |
| `src/mne_rt/modalities.py` | one `Modality` class per neurofeedback modality, its defaults in `__init__`; `_ModalityMixin`, what they read from the stream |
| `src/mne_rt/protocols/` | adaptive feedback protocols (`evaluate`, `reset`) |
| `src/mne_rt/preprocessing/` | artifact correction (ASR, LMS, GEDAI, ORICA, Maxwell) and bad channels, as MNE's `mne.preprocessing` |
| `src/mne_rt/io/` | `save_as_bids` and the BIDS files `RTStream.save` writes, as MNE's `mne.io` |
| `src/mne_rt/tools/` | deprecated until 1.6: forwards its old names, with a FutureWarning (`_moved.py`) |
| `src/mne_rt/_spectral.py`, `_graph.py`, `_inverse.py`, `_surface.py`, `_microstates.py` | the helpers the modalities and viewers share |
| `src/mne_rt/simulation.py` | simulated recordings (`simulate_label_rhythm`, `simulate_nf_session`) for tests and the gallery |
| `src/mne_rt/source.py` | source-space models; `supports_kernel` refuses what cannot be exact |
| `src/mne_rt/viz/` | the live viewers; `_theme.py` (plot look) and `_panel.py` (side panel look) are shared by all |
| `src/mne_rt/cli.py` | the `mne-rt` command |
| `src/mne_rt/data/` | files the code reads at run time (SessionMonitor's page), listed in `pyproject.toml`'s package-data |
| `src/mne_rt/_logging.py` | `logger` and the `@verbose` decorator |
| `examples/` | sphinx-gallery examples, run end to end without hardware |
| `docs/source/whats_new.rst` | the changelog: one entry per user-visible change |

Tests sit next to the code they test (`src/mne_rt/tests/`, `viz/tests/`,
`tools/tests/`, `preprocessing/tests/`, `io/tests/`, `protocols/tests/`), one file per module; `rt_stream.py`'s are
split by topic.

## Rules that are easy to break

**Real-time code.** Anything that can be precomputed (during the baseline or a
modality's `prepare`) must be: the per-window cost stays bounded. Where a
computation cannot be done exactly in time, refuse it rather than approximate
it. Nothing on the Qt main thread may block acquisition: viewers refresh from a
timer and read from a queue (see `NFPlot`, `RawPlot`).

**Qt is optional.** `import mne_rt` must work without a Qt binding. Import Qt,
pyqtgraph and the viewers only inside `mne_rt.viz` (whose viewers load lazily)
or inside the function that opens windows, after `require_qt(...)`.

**Viewer tests.** Use the `_destroy_widgets` fixture (most viewer test modules
opt in through `pytestmark`). Never call `deleteLater()` in a test: the
deletion runs in a later test's event loop and crashes it. A test that runs a
`record_main` session with windows belongs in `src/mne_rt/tests/`, not
`viz/tests/`.

**Test speed and timing.** Sessions on `connect_to_array` /
`connect_marker_array` use the `fast_clock` fixture (10x real time). A test
that checks timing on the real clock is marked `real_time`. Tests must pass in
any order and in parallel. Prefer extending a parametrized table to adding a
near-copy of an existing test.

**Viewers' look.** Colours, fonts, axes and panel widgets come from
`viz/_theme.py` and `viz/_panel.py`; don't hard-code a new palette in a viewer.

**Conventions.** NumPy-style docstrings; public functions and methods take
`verbose=` and use `@verbose`; log through `mne_rt._logging.logger`, never
`print`. Comments say why, not what. Add a `whats_new.rst` entry for anything a
user would notice.

**Dependencies and licences.** A new dependency or raised bound gets a comment
in `pyproject.toml` saying why (CI tests the lower bounds). `gedai` is
non-commercial and patent-pending: it stays an opt-in extra, never in `full`.
Don't copy code from other projects' specialised algorithms.

**CI and security.** Don't weaken or suppress a check (ruff rules, zizmor
findings, pytest markers) to make a change pass; fix the cause, or ask.

## Before handing a change back

1. `pre-commit run --all-files` passes.
2. The tests above pass, with tests added or updated for the change.
3. Docstrings, `whats_new.rst` and, for a new viewer or modality, the docs page
   that lists them are updated.
4. Say what you could not verify (hardware, a real LSL stream, a platform).
