# Contributing to MNE-RT

Thanks for your interest in MNE-RT. Bug reports, documentation fixes, new
neurofeedback modalities, protocols and visualisation windows are all welcome.

If you only want to **report a problem or ask a question**, see
[SUPPORT.md](SUPPORT.md) instead — you do not need to read this file.

By participating you agree to abide by our
[Code of Conduct](CODE_OF_CONDUCT.md).

## Getting set up

MNE-RT needs Python ≥ 3.11. The live windows also need a Qt binding (PyQt6 or
PySide6); without one, `import mne_rt` still works, and opening a window says
how to install one. Developing it, install one: the viewer tests need it.

```bash
git clone https://github.com/mne-rt-org/mne-rt.git
cd mne-rt
pip install -e ".[dev,lint,pyqt6]"     # or pyside6 instead of pyqt6
```

Check the install:

```bash
mne-rt info                 # prints MNE-RT and dependency versions
mne-rt demo --duration 10   # runs the full pipeline, no amplifier needed
```

Some source-space tests need FreeSurfer anatomy (`fetch_fsaverage`, ~700 MB) and
are marked `slow`. Skip them while iterating:

```bash
pytest -m "not slow"
```

## Before you open a pull request

CI runs exactly these, so run them locally first:

```bash
pre-commit run --all-files   # the Style job: ruff, file checks, zizmor
pytest -m "not slow"
```

`pre-commit` comes with the `lint` extra. Run `pre-commit install` once per
clone and the style checks run, fixing what they can, before every commit. They
include [zizmor](https://docs.zizmor.sh), which audits the GitHub workflows for
security problems. The tool versions are pinned in `.pre-commit-config.yaml`
(`pre-commit autoupdate` moves them on), and Dependabot opens a weekly pull
request updating the workflows' actions.

`ruff format src` fixes formatting in place. CI additionally runs the full
suite on Linux (Python 3.11–3.14, one job with every optional extra), macOS and
Windows; a `minimum` job that installs every dependency at its declared lower
bound — if you add a dependency or raise a bound, say why in a comment next to
it, as the existing bounds in `pyproject.toml` do; and a `pre` job against the
unreleased numpy, scipy, MNE and friends, which reports without blocking.

## Workflow

- Work on a branch off `main` and open a pull request; `main` is not pushed to
  directly.
- Keep one logical change per pull request.
- Add or update tests for anything you change. As in MNE-Python, tests live
  next to the code they test: `src/mne_rt/tests/` for the core,
  `src/mne_rt/viz/tests/`, `src/mne_rt/tools/tests/`,
  `src/mne_rt/preprocessing/tests/`, `src/mne_rt/io/tests/` and
  `src/mne_rt/protocols/tests/`, each test file named after the module it
  tests. `rt_stream.py` is the exception: its tests are split by topic
  (`test_rt_stream.py`, `test_connection.py`, `test_record_main.py`,
  `test_markers.py`, `test_run_blocks.py`, `test_save_report.py`). The suite is large
  (1100+ tests) and it is what keeps the real-time paths honest.
- A test that runs a session on `connect_to_array` / `connect_marker_array`
  should use the `fast_clock` fixture (most `src/mne_rt/tests` modules opt in
  through `pytestmark`), which runs it 10x faster than real time; sessions on a
  real LSL stream keep the real clock. Mark a test that checks timing
  precisely `real_time`.
- The tests run in any order, and in parallel: `pytest -n auto --dist loadfile -m "not real_time"`,
  then `pytest -m real_time` on its own, as CI does, so the other workers'
  load cannot skew the tests that time the real clock (`loadfile` keeps
  each file on one worker, so a module's fixtures are built once). A viewer test tears its
  windows down with `_destroy_widgets`, which closes them and never calls
  `deleteLater()`: that left deletions for a later test's event loop, which
  crashed.
- Add a line to `docs/source/whats_new.rst` under the current unreleased version.
- Public functions and methods use NumPy-style docstrings and accept a
  `verbose=` keyword, following MNE-Python's conventions.

## Releasing

For maintainers.

1. Open a release pull request:
   - set the version in `pyproject.toml`, `docs/source/conf.py` (`release`) and
     `CITATION.cff` (`version`, `date-released`);
   - date the version in `docs/source/whats_new.rst`;
   - for a new `X.Y` (not a patch release), update
     `docs/source/_static/versions.json`, the version switcher's list: add
     `X.Y (stable)` with the `stable/` URL and `"preferred": true`, and move
     the previous stable to its own folder (`.../mne-rt/<previous X.Y>/`),
     without "(stable)" or `preferred`.
2. Once it is merged, tag it and publish the GitHub release:
   `git tag -a vX.Y.Z -m "MNE-RT X.Y.Z"`, `git push origin vX.Y.Z`, then
   `gh release create vX.Y.Z --verify-tag`. Publishing runs
   `.github/workflows/release.yml`, which uploads to PyPI.
3. Publish its docs as `X.Y/` and `stable/`:
   `gh workflow run docs.yml --ref vX.Y.Z -f release=X.Y`.
4. conda-forge's bot opens a pull request on
   [mne-rt-feedstock](https://github.com/conda-forge/mne-rt-feedstock) within
   a day: check its dependencies against `pyproject.toml`, and merge it.

The docs of `main` are published as `dev/` on every merge; step 3 publishes
a version's docs again whenever needed.

## Policy on AI assistance

Adapted from MNE-Python's. A neurofeedback session runs on people, so a
change here needs human judgment about the signal processing, the real-time
constraints and the experiment it will run in.

- Do not open issues or pull requests produced by fully automated tools; they
  may be closed without review.
- Review every change an AI tool helped with: you should understand it, have
  tested it, and be able to explain it on request before you submit it under
  your name. Take care that AI-written code does not reproduce passages of a
  specialised algorithm from elsewhere, which can break its licence.
- Say in the pull request which tools you used, and the manner and scope of
  their help (the pull request template has examples).

This policy may change as these tools do.

## Extending MNE-RT

The package is built so that the parts that vary between studies are small,
self-contained classes. To add one, copy the nearest existing example:

**A neurofeedback modality.** Add a `Modality` subclass to
`src/mne_rt/modalities.py` (on `_BuiltinModality`, beside the nearest existing one)
with its `name` and `needs`, its parameters and defaults in `__init__` (the
modalities page shows them), anything that can be computed once per session in
`prepare(ctx)`, and `__call__(window)` returning one float per window. Register
it in the tuple at the end of the file and give it a display scale (`_nf_scale`).

**A protocol.** Add a class in `src/mne_rt/protocols/` implementing
`evaluate(value) -> (crossed, magnitude)`, `reset()`, and — if it has one — a
`current_threshold` property, which `NFPlot` draws as a live threshold line.
Export it from `src/mne_rt/protocols/__init__.py`.

**An artifact-correction method.** Add a class in `src/mne_rt/preprocessing/`
with `fit()` / `transform()`, export it from its `__init__.py`, then wire it into `_correct` and
`_VALID_ARTIFACT_METHODS` in `src/mne_rt/rt_stream.py`.

**A visualisation window.** Add a class in `src/mne_rt/viz/`. Anything drawn on
the Qt main thread must not block acquisition; follow the existing
`NFPlot`/`RawPlot` pattern of a timer-driven refresh reading from a queue.

Real-time code has one extra rule: **anything that can be precomputed must be**.
The online step should be a bounded per-window cost. Where a computation cannot
meet that bar exactly, prefer refusing it to returning an approximation — see
`SourceModel.supports_kernel` in `src/mne_rt/source.py` for the pattern.

## Working with AI coding agents

[AGENTS.md](AGENTS.md) gives coding agents the commands, a map of the code and
the rules above in short. The Policy on AI assistance applies to their work.

## Documentation

```bash
pip install -e ".[docs,pyqt6]"
cd docs && make html SPHINXOPTS="-j auto"                     # output in docs/_build/html
MNE_RT_PLOT_GALLERY=0 make html SPHINXOPTS="-j auto -W"     # the pages only, as pull requests build them
```

Examples in `examples/` are executed by sphinx-gallery, so they must run
end-to-end without hardware. They run in parallel worker processes, without
`conf.py`'s mocks, which is why a Qt binding is needed. A pull request's docs
build skips them and fails on any warning.

Once the examples have run, a second build skips those that did not change,
and with them which API objects they use: the API pages it rebuilds then lose
their "Examples using ..." sections. Run `make clean` first when checking them.
