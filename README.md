<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mne-rt-org/mne-rt/main/docs/source/_static/mne_rt_logo_dark.png">
    <img src="https://raw.githubusercontent.com/mne-rt-org/mne-rt/main/docs/source/_static/mne_rt_logo.png" alt="MNE-RT Logo" width="440"/>
  </picture>
</p>

<p align="center">
  <strong>Real-time M/EEG in Python, from the amplifier to the feedback</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/mne-rt/"><img alt="PyPI" src="https://img.shields.io/pypi/v/mne-rt?color=blue"></a>
  <a href="https://anaconda.org/conda-forge/mne-rt"><img alt="conda-forge" src="https://img.shields.io/conda/vn/conda-forge/mne-rt?color=blue"></a>
  <a href="https://pypi.org/project/mne-rt/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/mne-rt"></a>
  <a href="https://github.com/mne-rt-org/mne-rt/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/mne-rt-org/mne-rt/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://mne-rt-org.github.io/mne-rt/stable/"><img alt="Docs" src="https://img.shields.io/badge/docs-online-brightgreen?logo=readthedocs&logoColor=white"></a>
  <a href="https://github.com/mne-rt-org/mne-rt/blob/main/LICENSE"><img alt="License: BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-green"></a>
</p>

<p align="center">
  <a href="https://mne-rt-org.github.io/mne-rt/stable/get_started.html"><strong>Get started</strong></a> ·
  <a href="https://mne-rt-org.github.io/mne-rt/stable/install.html">Installation</a> ·
  <a href="https://mne-rt-org.github.io/mne-rt/stable/documentation/index.html">Documentation</a> ·
  <a href="https://mne-rt-org.github.io/mne-rt/stable/api.html">API Reference</a> ·
  <a href="https://mne-rt-org.github.io/mne-rt/stable/whats_new.html">What's new</a>
</p>

---

**MNE-RT** is an open-source Python library for real-time M/EEG signal
processing and analysis, built on [MNE-Python](https://mne.tools),
[MNE-LSL](https://mne.tools/mne-lsl) and
[MNE-Connectivity](https://mne.tools/mne-connectivity). It covers the whole
real-time pipeline, from the amplifier to a 3-D brain display, in one API made
for neurofeedback, BCI, and clinical or basic-science monitoring.

| | |
|---|---|
| [**Neurofeedback**](https://mne-rt-org.github.io/mne-rt/stable/auto_tutorials/features/index.html) | 22 features in sensor or source space, rewarded by adaptive or sham protocols and sent over OSC or LSL |
| [**BCI and decoding**](https://mne-rt-org.github.io/mne-rt/stable/decoding.html) | a classifier trained on calibration epochs with MNE and scikit-learn, queried every window, and epochs averaged live as they arrive |
| [**Artifact correction**](https://mne-rt-org.github.io/mne-rt/stable/denoising.html) | ASR, online ICA, adaptive LMS, GEDAI and Maxwell filtering as data arrive, with bad channels and bad windows flagged |
| [**Monitoring and quality**](https://mne-rt-org.github.io/mne-rt/stable/viz/operatorpanel.html) | each channel's quality, the session's state, pauses, marks and notes; and read-only, in a browser elsewhere |
| [**Studies and replay**](https://mne-rt-org.github.io/mne-rt/stable/auto_examples/index.html#study-design) | blocks, sham and transfer runs, saved in BIDS; any session replayed window by window, and a subject's runs compared |
| [**Live viewers**](https://mne-rt-org.github.io/mne-rt/stable/visualization.html) | sixteen windows, from raw traces and evoked responses to the 3-D brain and the spectrum over time |

**A session, end to end.** The participant's EEG or MEG reaches MNE-RT over
LSL. Once, before the loop, the baseline finds the bad channels and fits the
artifact models, the source kernel and the protocol's reference. Then every
window is cleaned, its features extracted and combined, and judged by the
protocol; the feedback goes over OSC or LSL to PsychoPy, Unity or Max, and the
task's markers come back over LSL. The live viewers and the operator panel show
the session as it runs, and every window is saved in BIDS, to be replayed and
compared after the session. See [how a session runs](https://mne-rt-org.github.io/mne-rt/stable/documentation/session.html).

No amplifier is needed to try it: a recording played back over LSL stands in
for one, through the whole pipeline.

## Installation

```bash
pip install "mne-rt[pyqt6]"          # or: conda install -c conda-forge mne-rt pyqt6
mne-rt demo                          # a 2-minute session on a played-back recording
```

<details>
<summary>More ways to install</summary>

The live windows need a Qt binding: PyQt6 (`mne-rt[pyqt6]`) or PySide6
(`mne-rt[pyside6]`). `pip install mne-rt` alone installs none, which suits a
session without windows, analysis and the CLI.

```bash
pip install "mne-rt[full,pyqt6]"                   # + 3-D viz, dev tools, docs
mamba install -c conda-forge mne-rt pyqt6           # conda-forge, with mamba
uv pip install "mne-rt[pyqt6]"                      # with uv

git clone https://github.com/mne-rt-org/mne-rt.git  # development install
cd mne-rt && pip install -e ".[dev,pyqt6]"
```

`mne-rt info` prints the versions of MNE-RT and its dependencies.

</details>

## Quick start

```python
from mne_rt import RTStream
from mne_rt.protocols import ZScoreProtocol

nf = RTStream(
    "01",                          # the participant
    session="01",
    subjects_dir="nf_data",        # where everything is saved
    montage="easycap-M1",
    bandpass_freq=(1.0, 40.0),     # applied to the stream as it arrives
    notch_freq=50.0,
)
nf.connect_to_lsl(mock_lsl=True)   # an amplifier: stream_name="MyAmp"
nf.record_baseline(baseline_duration=60)
nf.find_bad_channels()             # leaves them out of the session
nf.record_main(
    duration=300,
    modality="sensor_power",       # alpha power, 8 to 13 Hz
    protocol=ZScoreProtocol(direction="up", zscore_threshold=0.5),
)
```

Every half second, the alpha power of the last second is computed and
rewarded when it is half a standard deviation above its running mean. The
session is saved under `subjects_dir` in BIDS; `nf.create_report()` makes its
HTML report. [Get started](https://mne-rt-org.github.io/mne-rt/stable/get_started.html) goes through it step by step.

<details>
<summary>From the command line</summary>

```bash
mne-rt demo --duration 60 --modality sensor_power erd_ers
mne-rt baseline --subject 01 --session 01 --subjects-dir nf_data --mock --duration 60
mne-rt run --subject 01 --session 01 --subjects-dir nf_data --mock --duration 300 \
           --modality sensor_power --zscore-threshold 0.5
```

A similar session, without the band-pass, the notch or the bad-channel search,
which the command line does not offer yet. With an amplifier, pass
`--stream-name` in place of `--mock`. See the [command line reference](https://mne-rt-org.github.io/mne-rt/stable/cli.html).

</details>

<details>
<summary>How MNE-RT relates to MNE-LSL and mne-realtime</summary>

- **[MNE-LSL](https://mne.tools/mne-lsl)** is the actively maintained streaming
  library for the [Lab Streaming Layer](https://github.com/sccn/labstreaminglayer):
  stream inlets and outlets, a player to replay files, a recorder and real-time
  epoching. MNE-RT uses it for data acquisition.
- **MNE-RT** (this package) builds the closed loop on top of it: feature
  modalities, adaptive protocols, artifact correction, feature combiners,
  feedback output, live viewers, session saving and a CLI.
- **[mne-realtime](https://github.com/mne-tools/mne-realtime)**, the original
  real-time extension for MNE-Python, is no longer maintained and not meant for
  new projects.

</details>

## Getting help

Questions go to [GitHub Discussions](https://github.com/mne-rt-org/mne-rt/discussions),
bugs to [GitHub Issues](https://github.com/mne-rt-org/mne-rt/issues) (see
[SUPPORT.md](https://github.com/mne-rt-org/mne-rt/blob/main/SUPPORT.md) for what to include). Contributions are welcome: see
[CONTRIBUTING.md](https://github.com/mne-rt-org/mne-rt/blob/main/CONTRIBUTING.md) and our [Code of Conduct](https://github.com/mne-rt-org/mne-rt/blob/main/CODE_OF_CONDUCT.md).

## Citing

If MNE-RT helped your research, please cite it as [the documentation
says](https://mne-rt-org.github.io/mne-rt/stable/documentation/citing.html); GitHub's "Cite this repository" reads the
same from [CITATION.cff](https://github.com/mne-rt-org/mne-rt/blob/main/CITATION.cff).

## Acknowledgements

<p align="center">
  MNE-RT is supported by the <a href="https://www.snf.ch/en">Swiss National Science Foundation</a>
  (grant 208164, <em>Advancing Neurofeedback in Tinnitus</em>) and the
  <a href="https://www.fcbg.ch">Fondation Campus Biotech Geneva</a>.
</p>

## License

[BSD 3-Clause](https://github.com/mne-rt-org/mne-rt/blob/main/LICENSE) © 2024–2027 Payam S. Shabestari

<details>
<summary>Note on the optional <code>gedai</code> dependency</summary>

The adaptive multiband GEDAI denoiser (`mne_rt.preprocessing.AdaptiveMultibandGEDAIDenoiser`,
`RTStream.fit_gedai(multiband=...)`) needs the [`gedai`](https://pypi.org/project/gedai/)
package, which is distributed under the
[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0)
and covers a patent-pending algorithm with no commercial patent grant. It is
**not** installed by `pip install mne-rt` or `mne-rt[full]`; install it with
`pip install "mne-rt[gedai]"`. **Commercial use of that feature is not covered
by MNE-RT's license** and may need a separate agreement with the `gedai`
licensor. `mne_rt.preprocessing.GEDAIDenoiser` does not use `gedai`.

</details>

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mne-rt-org/mne-rt/main/docs/source/_static/funders_dark.png">
    <img alt="Swiss National Science Foundation, Campus Biotech, Fondation Campus Biotech Geneva and Neuro" src="https://raw.githubusercontent.com/mne-rt-org/mne-rt/main/docs/source/_static/funders.png" width="720">
  </picture>
</p>
