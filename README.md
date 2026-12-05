<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mne-rt-org/mne-rt/main/docs/source/_static/mne_rt_logo_dark.png">
    <img src="https://raw.githubusercontent.com/mne-rt-org/mne-rt/main/docs/source/_static/mne_rt_logo.png" alt="MNE-RT Logo" width="440"/>
  </picture>
</p>

<p align="center">
  <strong>Real-time M/EEG signal processing, from amplifier to 3-D brain display</strong>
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
  <a href="https://mne-rt-org.github.io/mne-rt/stable/install.html">Install</a> ·
  <a href="https://mne-rt-org.github.io/mne-rt/stable/tutorial.html">Tutorial</a> ·
  <a href="https://mne-rt-org.github.io/mne-rt/stable/auto_examples/index.html">Examples</a> ·
  <a href="https://mne-rt-org.github.io/mne-rt/stable/visualization.html">Live viewers</a> ·
  <a href="https://mne-rt-org.github.io/mne-rt/stable/api.html">API</a> ·
  <a href="https://mne-rt-org.github.io/mne-rt/stable/whats_new.html">What's new</a>
</p>

---

**MNE-RT** is a Python framework for closed-loop **neurofeedback, BCI and
real-time monitoring** with M/EEG. Built on [MNE-Python](https://mne.tools),
[MNE-LSL](https://mne.tools/mne-lsl) and
[MNE-Connectivity](https://mne.tools/mne-connectivity), it covers the whole loop
in one API: acquisition, online artifact correction, neural features in sensor
and source space, adaptive feedback, live displays and BIDS-compatible saving.

| | |
|---|---|
| **22 neural feature modalities** | band power, ERD/ERS, laterality, Hjorth, microstates, CFC, connectivity, graph Laplacian, … in sensor and source space |
| **10 adaptive protocols** | z-score, threshold, percentile, staircase, operant, RL, sham, multi-band, cross-session transfer |
| **5 online artifact correctors** | ASR, adaptive LMS, GEDAI, ORICA, real-time Maxwell/SSS (MEG) |
| **10 live viewers** | raw, NF signal, epochs, topomap, 3-D brain, butterfly, ERP comparison, ERP sensor grid, TFR, connectivity |
| **Feedback output** | OSC (Max/MSP, SuperCollider) and LSL (PsychoPy, OpenViBE, BCI2000) |
| **No hardware needed** | a mock mode replays a recording through LSL, for the whole pipeline |

## Installation

```bash
pip install "mne-rt[pyqt6]"          # or: conda install -c conda-forge mne-rt pyqt6
mne-rt demo                          # a 2-minute mock neurofeedback session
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

nf = RTStream(subject_id="sub01", session="01", subjects_dir="/data/subjects",
              montage="easycap-M1")
nf.connect_to_lsl(mock_lsl=True)    # a live LSL stream, or a replayed file
nf.record_baseline(duration=120)    # bad channels, ICA, noise covariance
nf.record_main(
    duration=300,
    modality=["sensor_power", "erd_ers"],
    protocol=ZScoreProtocol(direction="up", zscore_threshold=0.5),
    show_nf_signal=True,
    show_topo=True,
)
nf.save()                           # BIDS-compatible JSON + TSV
```

<details>
<summary>The same from the command line</summary>

```bash
mne-rt demo --duration 60 --modality sensor_power erd_ers
mne-rt baseline --subject sub01 --subjects-dir /data --session 01
mne-rt run --subject sub01 --subjects-dir /data --duration 600 \
           --modality sensor_power erd_ers --artifact-correction asr \
           --topo --brain
```

See the [CLI reference](https://mne-rt-org.github.io/mne-rt/stable/cli.html).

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

If you use MNE-RT in your research, please cite
[Shabestari et al., IEEE CBMS 2025](https://doi.org/10.1109/CBMS65348.2025.00074).

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{shabestari2025advances,
  title        = {Advances on Real Time {M/EEG} Neural Feature Extraction},
  author       = {Shabestari, Payam S. and Ribes, Delphine and D{\'e}fayes, Lara
                  and Cai, Danpeng and Groves, Emily and Behjat, Harry H.
                  and Van de Ville, Dimitri and Kleinjung, Tobias
                  and Naas, Adrian and Henchoz, Nicolas
                  and Sonderegger, Andreas and Neff, Patrick},
  booktitle    = {2025 IEEE 38th International Symposium on Computer-Based
                  Medical Systems (CBMS)},
  publisher    = {IEEE},
  year         = {2025},
  pages        = {337--338},
  doi          = {10.1109/CBMS65348.2025.00074}
}
```

</details>

## Acknowledgements

<p align="center">
  MNE-RT is supported by the <a href="https://www.snf.ch/en">Swiss National Science Foundation</a>
  (grant 208164, <em>Advancing Neurofeedback in Tinnitus</em>) and the
  <a href="https://www.fcbg.ch">Fondation Campus Biotech Geneva</a>.
</p>

## License

[BSD 3-Clause](https://github.com/mne-rt-org/mne-rt/blob/main/LICENSE) © 2024–2026 Payam S. Shabestari

<details>
<summary>Note on the optional <code>gedai</code> dependency</summary>

The adaptive multiband GEDAI denoiser (`mne_rt.tools.AdaptiveMultibandGEDAIDenoiser`,
`RTStream.fit_gedai(multiband=...)`) needs the [`gedai`](https://pypi.org/project/gedai/)
package, which is distributed under the
[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0)
and covers a patent-pending algorithm with no commercial patent grant. It is
**not** installed by `pip install mne-rt` or `mne-rt[full]`; install it with
`pip install "mne-rt[gedai]"`. **Commercial use of that feature is not covered
by MNE-RT's license** and may need a separate agreement with the `gedai`
licensor. `mne_rt.tools.GEDAIDenoiser` does not use `gedai`.

</details>

---

<p align="center">
  <a href="https://www.snf.ch/en">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mne-rt-org/mne-rt/main/docs/source/_static/SNF_dark.png">
      <img alt="Swiss National Science Foundation" src="https://raw.githubusercontent.com/mne-rt-org/mne-rt/main/docs/source/_static/SNF.png" height="60">
    </picture>
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mne-rt-org/mne-rt/main/docs/source/_static/fcbg-logo-dark.png">
    <img src="https://raw.githubusercontent.com/mne-rt-org/mne-rt/main/docs/source/_static/fcbg-logo.png" alt="Fondation Campus Biotech Geneva" height="96">
  </picture>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="https://raw.githubusercontent.com/mne-rt-org/mne-rt/main/docs/source/_static/neuro-logo.png" alt="Neuro" height="96">
</p>
<p align="center">
  <sub>Developed by <strong>Payam S. Shabestari</strong></sub>
</p>
