"""Draw the gallery's card thumbnails.

One picture per tutorial and example, all in the same style: no axes or tick
labels, the site's colours, a transparent background that suits light and
dark mode, and a shape that says what the page is about. Each is drawn from
made-up signals, so this runs in seconds and needs nothing but fsaverage (for
the source-space card).

Run from the repository root::

    python docs/make_thumbnails.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

OUT = Path(__file__).parent / "source" / "_static" / "thumbs"
LAV, PURPLE, BLUE, TEAL, DARK_TEAL = "#9d86c9", "#7a58b0", "#5b8fd0", "#2fb3c4", "#1f7f8e"
CORAL = "#e07a5f"  # artifacts and bad channels only
GREY = "#8a8f98"
SHADE = (0.55, 0.57, 0.6, 0.14)
RNG = np.random.default_rng(7)
THUMBS = {}


def thumb(name):
    def register(draw):
        THUMBS[name] = draw
        return draw

    return register


def canvas(rows=1, cols=1, **kwargs):
    fig, axes = plt.subplots(rows, cols, figsize=(6.4, 4.0), dpi=100, **kwargs)
    for ax in np.atleast_1d(axes).ravel():
        ax.set_axis_off()
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.06, top=0.94)
    return fig, axes


def smooth(x, width=15):
    k = np.hanning(width)
    return np.convolve(x, k / k.sum(), mode="same")


def blocks(ax, starts, width):
    for s in starts:
        ax.axvspan(s, s + width, color=SHADE, lw=0)


def eeg(n=1200, amp=1.0, freq=10, seed=None):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 120
    return amp * np.sin(2 * np.pi * freq / 12 * t) + 0.5 * smooth(rng.standard_normal(n), 5)


def topo(ax, values):
    info = mne.create_info(mne.channels.make_standard_montage("biosemi64").ch_names, 256.0, "eeg")
    info.set_montage("biosemi64")
    mne.viz.plot_topomap(
        values(info),
        info,
        axes=ax,
        show=False,
        sensors=False,
        contours=0,
        cmap="RdBu_r",
        outlines="head",
        sphere=0.095,
    )
    for line in ax.lines:
        line.set_color(GREY)
        line.set_linewidth(1.6)


def near(info, ch, width=0.04):
    pos = np.array([info["chs"][i]["loc"][:3] for i in range(len(info["ch_names"]))])
    c = pos[info["ch_names"].index(ch)]
    return np.exp(-np.sum((pos - c) ** 2, 1) / (2 * width**2))


# Introduction


@thumb("10_overview")
def _(fig, ax):
    t = np.linspace(0, 1, 400)
    a = smooth(np.sin(2 * np.pi * 2 * t) + 0.3 * RNG.standard_normal(400), 25)
    b = smooth(np.cos(2 * np.pi * 1.3 * t) + 0.3 * RNG.standard_normal(400), 25)
    ax.plot(t, a + 2.2, color=LAV, lw=2.5)
    ax.plot(t, b + 2.2, color=BLUE, lw=2.5)
    ax.plot(t, (a + b) / 2 - 1.2, color=PURPLE, lw=4)
    for x0 in (0.47, 0.53):
        ax.add_patch(
            FancyArrowPatch(
                (x0, 1.2), (0.5, -0.2), arrowstyle="-|>", mutation_scale=22, color=GREY, lw=2
            )
        )


@thumb("20_first_session")
def _(fig, ax):
    t = np.linspace(0, 40, 800)
    power = (
        1 + np.clip(np.sin(2 * np.pi * t / 10), 0, None) ** 2 * 3 + 0.15 * RNG.standard_normal(800)
    )
    power = smooth(power, 21)
    ax.fill_between(t, 1.6, power + 1.6, color=TEAL, alpha=0.18, lw=0)
    ax.plot(t, power + 1.6, color=TEAL, lw=3)
    rewarded = power > 2.2
    ax.bar(t[rewarded][::6], 1.0, width=0.35, bottom=0, color=PURPLE)


@thumb("30_after_the_session")
def _(fig, ax):
    t = np.linspace(0, 14, 500)
    for shift, color in ((0, LAV), (0.9, PURPLE)):
        ax.plot(t, np.abs(np.sin(np.pi * (t - shift) / 5)) ** 1.5, color=color, lw=3.5)
    ax.set_ylim(-0.6, 1.3)
    ax.text(0.2, -0.45, "run 1", color=LAV, fontsize=18, fontweight="bold")
    ax.text(3.0, -0.45, "run 2", color=PURPLE, fontsize=18, fontweight="bold")


@thumb("40_measure_latency")
def _(fig, ax):
    for shift, color in ((0.0, BLUE), (0.45, PURPLE)):
        x = np.sort(RNG.uniform(0, 1, 60)) + shift
        ax.step(x, np.linspace(0, 1, x.size), where="post", color=color, lw=3.5)
        ax.plot(np.median(x), 0.5, "o", color=color, ms=14, mec="white", mew=3)
    ax.set_xlim(-0.1, 1.55)
    ax.set_ylim(-0.08, 1.08)


# Real-time features


@thumb("10_band_power")
def _(fig, ax):
    t = np.arange(1200)
    blocks(ax, [0, 800], 400)
    ax.plot(t, eeg(seed=1) * np.where((t < 400) | (t >= 800), 1.0, 0.3) + 3, color=GREY, lw=1)
    env = smooth(np.where((t < 400) | (t >= 800), 1.0, 0.3), 120)
    ax.plot(t, env * 2 - 1.5, color=TEAL, lw=4)


@thumb("20_spectral_peak")
def _(fig, ax):
    f = np.linspace(2, 30, 400)
    for peak, color in ((8.8, LAV), (10.2, PURPLE), (11.6, BLUE)):
        spec = 1 / f + 0.35 * np.exp(-((f - peak) ** 2) / 1.2)
        ax.plot(f, spec, color=color, lw=3)
        ax.plot(peak, 1 / peak + 0.35, "o", color=color, ms=11)
    ax.set_ylim(0, 0.6)


@thumb("30_time_domain")
def _(fig, ax):
    t = np.linspace(0, 4, 800)
    ax.plot(t, np.sin(2 * np.pi * 3 * t) + 4.5, color=TEAL, lw=3)
    ax.plot(t, 0.8 * smooth(RNG.standard_normal(800), 7) * 3 + 1.8, color=GREY, lw=1.6)
    ax.plot(t, -1.2 * np.exp(-((t - 2) ** 2) / 0.5) - 1, color=PURPLE, lw=4)


@thumb("40_microstates")
def _(fig, axes):
    patterns = [
        lambda i: near(i, "Fp1", 0.09) - near(i, "O2", 0.09),
        lambda i: near(i, "Fp2", 0.09) - near(i, "O1", 0.09),
        lambda i: (
            near(i, "Fz", 0.07) + near(i, "Oz", 0.07) - near(i, "T7", 0.06) - near(i, "T8", 0.06)
        ),
        lambda i: near(i, "Cz", 0.05),
    ]
    for ax, p in zip(axes, patterns):
        topo(ax, p)


@thumb("50_connectivity")
def _(fig, ax):
    n = 10
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 2
    xy = np.c_[np.cos(ang), np.sin(ang)]
    pairs = [
        (0, 5, 5.5, PURPLE),
        (2, 7, 3.5, TEAL),
        (1, 4, 2.2, LAV),
        (6, 9, 2.2, BLUE),
        (3, 8, 1.5, GREY),
    ]
    for a, b, w, color in pairs:
        ax.add_patch(
            FancyArrowPatch(
                xy[a], xy[b], connectionstyle="arc3,rad=0.35", arrowstyle="-", lw=w, color=color
            )
        )
    ax.scatter(*xy.T, s=230, color=DARK_TEAL, zorder=3)
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")


@thumb("60_source_space")
def _(fig, ax):
    subjects_dir = Path(mne.datasets.fetch_fsaverage(verbose=False)).parent
    surf = subjects_dir / "fsaverage" / "surf"
    rr, tris = mne.read_surface(surf / "lh.inflated")
    curv = mne.surface.read_curvature(surf / "lh.sulc", binary=False)
    label = mne.read_labels_from_annot(
        "fsaverage",
        "aparc",
        "lh",
        subjects_dir=subjects_dir,
        regexp="lateraloccipital",
        verbose=False,
    )[0]
    # Lateral view of the left hemisphere: looking along +x, faces toward -x seen.
    v = rr[tris]
    normal = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    seen = normal[:, 0] < 0
    order = np.argsort(v[seen, :, 0].mean(1))[::-1]  # far first
    faces = tris[seen][order]
    act = np.zeros(len(rr))
    act[label.vertices] = 1.0
    act = act[faces].mean(1)
    gray = np.where(curv[faces].mean(1) > 0, 0.55, 0.72)
    colors = np.c_[gray, gray, gray, np.ones_like(gray)]
    colors[act > 0.3] = matplotlib.colors.to_rgba(CORAL)
    polys = np.stack([-rr[faces, 1], rr[faces, 2]], -1)
    ax.add_collection(PolyCollection(polys, facecolors=colors, edgecolors="none"))
    ax.set_aspect("equal")
    ax.autoscale()


# Feedback protocols


def _feature(n=300, seed=3):
    rng = np.random.default_rng(seed)
    return smooth(rng.standard_normal(n), 9) * 2.2 + np.linspace(0, 1, n)


@thumb("10_rewarding_a_level")
def _(fig, ax):
    x = _feature()
    t = np.arange(x.size)
    ax.plot(t, x, color=GREY, lw=1.8)
    ax.axhline(0.6, color=PURPLE, lw=3, ls="--")
    hit = x > 0.6
    ax.scatter(t[hit], x[hit], s=26, color=TEAL, zorder=3)


@thumb("20_adaptive_difficulty")
def _(fig, ax):
    n = 120
    level = np.r_[np.full(40, 0.0), np.full(40, 1.5), np.linspace(1.5, 0.4, 40)]
    stair = [0.0]
    for v in level[:-1]:
        stair.append(stair[-1] + (0.12 if stair[-1] < v else -0.12))
    t = np.arange(n)
    ax.plot(t, level + smooth(RNG.standard_normal(n), 5) * 0.5, color=GREY, lw=1.6)
    ax.step(t, stair, color=PURPLE, lw=3.5, where="post")


@thumb("30_schedules_and_controls")
def _(fig, ax):
    t = np.arange(300)
    alpha = smooth(RNG.standard_normal(300), 11) * 2 + 3
    theta = smooth(RNG.standard_normal(300), 11) * 2 - 1
    ax.plot(t, alpha, color=TEAL, lw=2.5)
    ax.plot(t, theta, color=LAV, lw=2.5)
    both = (alpha > 3.3) & (theta < -1.3)
    ax.vlines(t[both], -5.2, -4.2, color=PURPLE, lw=3)


# Artifact correction


@thumb("10_bad_channels_and_windows")
def _(fig, ax):
    t = np.arange(800)
    for k in range(6):
        y = eeg(800, 0.6, seed=10 + k)
        color, lw = GREY, 1.3
        if k == 2:
            y, color, lw = np.zeros(800), CORAL, 3
        if k == 4:
            y, color, lw = 0.9 * RNG.standard_normal(800), CORAL, 1.3
        ax.plot(t, y + 3 * k, color=color, lw=lw)
    ax.axvspan(500, 600, color=(0.88, 0.48, 0.37, 0.16), lw=0)


@thumb("20_eye_blinks")
def _(fig, ax):
    t = np.arange(1000)
    clean = eeg(1000, 0.5, seed=21)
    blink = sum(6 * np.exp(-((t - c) ** 2) / 300) for c in (200, 520, 820))
    ax.plot(t, clean + blink, color=CORAL, lw=2, alpha=0.75)
    ax.plot(t, clean, color=TEAL, lw=2.8)


@thumb("30_bursts_asr")
def _(fig, ax):
    t = np.arange(1000)
    clean = eeg(1000, 0.5, seed=31)
    burst = np.where((t > 350) & (t < 520), 3.2 * RNG.standard_normal(1000), 0)
    ax.plot(t, clean + burst, color=CORAL, lw=1.4, alpha=0.75)
    ax.plot(t, clean, color=TEAL, lw=2.8)


# Decoding


@thumb("10_fit_and_validate")
def _(fig, axes):
    topo(axes[0], lambda i: near(i, "C3", 0.04) - 0.3 * near(i, "C4", 0.04))
    topo(axes[1], lambda i: near(i, "C4", 0.04) - 0.3 * near(i, "C3", 0.04))


@thumb("20_decoding_live")
def _(fig, ax):
    t = np.linspace(0, 60, 600)
    cue = (np.floor(t / 10) % 2).astype(float)
    blocks(ax, [10, 30, 50], 10)
    p = smooth(cue + 0.18 * RNG.standard_normal(600), 41) * 0.8 + 0.1
    ax.plot(t, p, color=PURPLE, lw=4)
    ax.axhline(0.5, color=GREY, lw=1.5, ls=":")


# Examples


@thumb("ex_alpha_laterality_nf")
def _(fig, ax):
    t = np.linspace(0, 6, 600)
    lat = np.sin(2 * np.pi * t / 3) + 0.15 * smooth(RNG.standard_normal(600), 9)
    ax.fill_between(t, 0, lat, where=lat > 0, color=TEAL, alpha=0.35, lw=0)
    ax.fill_between(t, 0, lat, where=lat < 0, color=LAV, alpha=0.35, lw=0)
    ax.plot(t, lat, color=PURPLE, lw=3.5)
    ax.axhline(0, color=GREY, lw=1.2)


@thumb("ex_complete_nf_session")
def _(fig, axes):
    for ax, color, seed in zip(axes.ravel(), (TEAL, PURPLE, BLUE, LAV), range(4)):
        rng = np.random.default_rng(seed + 40)
        t = np.arange(400)
        y = np.clip(np.sin(2 * np.pi * t / 100 + seed), 0, None) + 0.12 * smooth(
            rng.standard_normal(400), 7
        )
        blocks(ax, [0, 100, 200, 300], 50)
        ax.plot(t, y, color=color, lw=2.8)


@thumb("ex_motor_imagery_nf")
def _(fig, ax):
    t = np.linspace(-1, 4, 500)
    left = 1 - 0.6 / (1 + np.exp(-(t - 0.5) * 4)) + 0.03 * smooth(RNG.standard_normal(500), 9)
    right = 1 - 0.15 / (1 + np.exp(-(t - 0.5) * 4)) + 0.03 * smooth(RNG.standard_normal(500), 9)
    ax.axvspan(0, 4, color=SHADE, lw=0)
    ax.plot(t, left, color=PURPLE, lw=3.5)
    ax.plot(t, right, color=TEAL, lw=3.5)


@thumb("ex_artifact_comparison")
def _(fig, ax):
    t = np.arange(1000)
    clean = eeg(1000, 0.5, seed=51)
    art = sum(5 * np.exp(-((t - c) ** 2) / 250) for c in (250, 700))
    art = art + np.where((t > 430) & (t < 520), 2.5 * RNG.standard_normal(1000), 0)
    ax.plot(t, clean + art + 7, color=CORAL, lw=1.6, alpha=0.8)
    for k, color in enumerate((TEAL, BLUE, PURPLE)):
        ax.plot(
            t,
            clean + 0.25 * smooth(RNG.standard_normal(1000), 9) + 2.5 - 2.6 * k,
            color=color,
            lw=2,
        )


@thumb("ex_bad_channel_detection")
def _(fig, ax):
    t = np.arange(300)
    for k in range(7):
        score = 0.3 + 0.1 * smooth(RNG.standard_normal(300), 15)
        color, lw = GREY, 1.6
        if k == 3:
            score = 0.3 + 0.9 / (1 + np.exp(-(t - 140) / 12))
            color, lw = CORAL, 3.5
        ax.plot(t, score + 0.02 * k, color=color, lw=lw)
    ax.axhline(0.8, color=PURPLE, lw=2, ls="--")


@thumb("ex_maxwell_realtime")
def _(fig, ax):
    t = np.arange(1000)
    drift = 3 * np.sin(2 * np.pi * t / 700)
    for k in range(4):
        sig = eeg(1000, 0.4, seed=60 + k)
        ax.plot(t, sig + drift * (1 - 0.2 * k) + 9 - 2.2 * k, color=LAV, lw=1.4)
    ax.plot(t, eeg(1000, 0.4, seed=60) - 1.5, color=PURPLE, lw=2.8)


@thumb("ex_erp_plots")
def _(fig, ax):
    t = np.linspace(-0.1, 0.5, 300)
    for amp, color in ((1.0, BLUE), (0.6, TEAL)):
        erp = amp * (
            -0.8 * np.exp(-((t - 0.1) ** 2) / 0.0006) + 1.2 * np.exp(-((t - 0.3) ** 2) / 0.003)
        )
        ax.fill_between(t, erp - 0.18, erp + 0.18, color=color, alpha=0.2, lw=0)
        ax.plot(t, erp, color=color, lw=3.5)
    ax.axvline(0, color=GREY, lw=1.5, ls=":")
    ax.axhline(0, color=GREY, lw=1)


@thumb("ex_motor_imagery_decode")
def _(fig, axes):
    for ax, (a, b) in zip(axes, (("C3", "C4"), ("C4", "C3"), ("Cz", "Pz"))):
        topo(ax, lambda i, a=a, b=b: near(i, a, 0.045) - 0.6 * near(i, b, 0.045))


@thumb("ex_sensor_connectivity")
def _(fig, axes):
    t = np.linspace(0, 30, 300)
    for ax, delayed_only in zip(axes, (False, True)):
        ax.axvspan(10, 20, color=SHADE, lw=0)
        level = np.select([t < 10, t < 20], [0.15, 0.05 if delayed_only else 0.95], 0.95)
        ax.plot(
            t[5:-5],
            smooth(level + 0.04 * RNG.standard_normal(300), 9)[5:-5],
            color=TEAL if delayed_only else BLUE,
            lw=4,
        )
        ax.set_ylim(-0.1, 1.1)


LAYOUT = {
    "ex_sensor_connectivity": (2, 1),
    "40_microstates": (1, 4),
    "10_fit_and_validate": (1, 2),
    "ex_motor_imagery_decode": (1, 3),
    "ex_complete_nf_session": (2, 2),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in THUMBS.items():
        fig, axes = canvas(*LAYOUT.get(name, (1, 1)))
        draw(fig, axes)
        fig.savefig(OUT / f"{name}.png", transparent=True)
        plt.close(fig)
        print(name)


if __name__ == "__main__":
    main()
