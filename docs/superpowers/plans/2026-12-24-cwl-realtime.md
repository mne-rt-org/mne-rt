# Real-time Carbon-Wire-Loop Correction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add one real-time, windowed carbon-wire-loop (CWL) artifact-correction vertical slice to MNE-RT.

**Architecture:** Keep numerical CWL regression in `CWLReferenceDenoiser`, expose it through `mne_rt.tools`, and integrate it in `RTStream.record_main` like LMS/ORICA/ASR. The denoiser requires a baseline-fit call and receives paired EEG/reference window arrays from the acquisition loop. It removes only explicit CWL/reference contamination; it does not implement MRI gradient, ECG/pulse, or carbon-wire hardware triggering.

**Tech Stack:** Python 3.11+, NumPy, SciPy, MNE-Python, pytest/xdist, ruff.

**Spec:** User-approved CWL design in this conversation.

## Global Constraints

- Preserve the existing `artifact_correction` API pattern and valid-method validation.
- The implementation is one additive slice: `artifact_correction="cwl"` only; no gradient or pulse methods.
- `CWLReferenceDenoiser.fit()` must validate shapes and finite inputs before state mutation.
- `transform()` must preserve `(channels, samples)` shape and reject use before fit.
- Reference delay is physical seconds and positive means shift reference later.
- Unknown reference channel names/picks and degenerate reference matrices must fail before a session starts.
- Keep an aligned stream trace; failed/rejected windows never leak stale correction.
- Add AI-assistance disclosure to the PR description, not to source docs.

## Review Focus

- **Short or edge windows:** test that fewer than `window_duration` samples still transform without silently padding or changing shape.
- **Degenerate reference matrix:** test constant/linearly dependent references reject instead of producing huge coefficients.
- **Delayed streaming:** test boundary/edge behavior and that delay shifts reference samples in the stated direction.
- **Reset/refit:** test reset clears coefficients and forces a fit before transform.
- **No reference contamination:** test clean EEG is not removed by a random reference: median residual stays near the input and coefficients are finite.

---

### Task 1: Standalone CWL denoiser

**Files:**
- Create: `src/mne_rt/tools/cwl.py`
- Modify: `src/mne_rt/tools/__init__.py`
- Test: `src/mne_rt/tools/tests/test_cwl.py`
- Modify: `src/mne_rt/tools/tests/test_cwl.py`

**Interfaces:**
- Consumes: two NumPy arrays `(channels, samples)` with a shared sampling frequency.
- Produces: `CWLReferenceDenoiser.fit(eeg, reference, sfreq) -> self`, `transform(eeg, reference) -> ndarray`, `update_and_denoise(eeg, reference, refit=False) -> ndarray`, `reset() -> None`.

- [ ] **Step 1: Expand the failing tests to cover delay, reset, degenerate references, and clean-reference leakage.**
- [ ] **Step 2: Run `pytest src/mne_rt/tools/tests/test_cwl.py -q` and verify FAILURES are implementation/API failures, not setup errors.**
- [ ] **Step 3: Implement the final standalone `CWLReferenceDenoiser` API in `src/mne_rt/tools/cwl.py`.**
- [ ] **Step 4: Export `CWLReferenceDenoiser` from `src/mne_rt/tools/__init__.py`.**
- [ ] **Step 5: Run the CWL test file and verify all tests pass.**
- [ ] **Step 6: Commit.**

### Task 2: RTStream setup API

**Files:**
- Modify: `src/mne_rt/rt_stream.py`
- Test: `src/mne_rt/tests/test_rt_stream.py`
- Test: `src/mne_rt/tests/test_record_options.py`

**Interfaces:**
- Consumes: `RTStream(..., artifact_correction="cwl")`, `fit_cwl(reference_picks=None, delay_seconds=0.0, window_duration=4.0, overlap=0.5, ridge=1e-6)` after `record_baseline()`.
- Produces: `RTStream.cwl` fitted denoiser and setup-time `RuntimeError` for missing/unusable references.

- [ ] **Step 1: Add failing constructor/fit tests for valid `cwl`, invalid method validation, missing template, unknown picks, too-short baseline, and degenerate references.**
- [ ] **Step 2: Run targeted tests and verify they fail for the missing API/state.**
- [ ] **Step 3: Add `"cwl"` to `_VALID_ARTIFACT_METHODS`, constructor parameters `cwl_reference_picks`, `cwl_delay_seconds`, `cwl_window_duration`, `cwl_overlap`, `cwl_ridge`.**
- [ ] **Step 4: Implement `fit_cwl()` that resolves picks from channel names or indices, fits on the baseline, and stores `self.cwl`.**
- [ ] **Step 5: Run targeted setup tests and verify pass.**
- [ ] **Step 6: Commit.**

### Task 3: record_main streaming integration

**Files:**
- Modify: `src/mne_rt/rt_stream.py`
- Test: `src/mne_rt/tests/test_record_main.py`

**Interfaces:**
- Consumes: `_cwl` setup state and each analysis window's EEG plus the raw reference channels.
- Produces: corrected EEG window passed to modality/computation and viewers; unchanged trace shape on setup/rejection errors.

- [ ] **Step 1: Add failing `record_main` tests for setup refusal before acquisition and successful correction of synthetic contamination.**
- [ ] **Step 2: Run targeted tests and verify fail for missing correction branch.**
- [ ] **Step 3: Split `artifact_correction="cwl"` setup in `record_main` before acquisition, refusing if `fit_cwl()` was not called.**
- [ ] **Step 4: In the acquisition correction branch, pass the correct paired data and reference data to `cwl.update_and_denoise(refit=True)`.**
- [ ] **Step 5: Add shape/reference-channel safeguards and run the targeted tests.**
- [ ] **Step 6: Commit.**

### Task 4: CLI/export/docs

**Files:**
- Modify: `src/mne_rt/cli.py`
- Modify: `src/mne_rt/__init__.py`
- Modify: `docs/source/whats_new.rst`
- Modify: `docs/source/artifacts.rst` if present, otherwise relevant artifact docs page

**Interfaces:**
- Consumes: CLI `--artifact-correction cwl` and CWL options.
- Produces: exported class, CLI setup call, documented safety/API behavior.

- [ ] **Step 1: Add failing CLI parsing/export tests for `cwl` and CWL options.**
- [ ] **Step 2: Run them and verify fail for missing CLI wiring.**
- [ ] **Step 3: Add CLI options and call `fit_cwl()` before `record_main`.**
- [ ] **Step 4: Export `CWLReferenceDenoiser` and add docs/changelog.**
- [ ] **Step 5: Run targeted tests and docs syntax checks.**
- [ ] **Step 6: Commit.**

### Task 5: Verification and PR

**Files:**
- Test: all modified test files.

- [ ] **Step 1: Run targeted CWL/tool/record-main/CLI tests.
- [ ] **Step 2: Run ruff check/format and `git diff --check`.**
- [ ] **Step 3: Run bulk pytest suite and real-time pytest suite; record known flakes.**
- [ ] **Step 4: Request independent review of the full diff.**
- [ ] **Step 5: Commit all remaining changes, push branch, open PR with `Fixes #43` and AI disclosure.**

**Do not implement gradient or pulse correction in this PR.**
