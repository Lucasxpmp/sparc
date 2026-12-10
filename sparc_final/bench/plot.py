#!/usr/bin/env python3
import csv
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

data = sys.argv[1] if len(sys.argv) > 1 else "data"
out = sys.argv[2] if len(sys.argv) > 2 else "plots"
os.makedirs(out, exist_ok=True)

serif = [
    f
    for f in ("Times New Roman", "TeX Gyre Termes", "Liberation Serif", "DejaVu Serif")
    if any(f == x.name for x in font_manager.fontManager.ttflist)
]
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": serif,
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "axes.grid": True,
        "grid.linewidth": 0.3,
        "grid.alpha": 0.5,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    }
)
PREC = [("fp64", "#1f4e9c"), ("fp32", "#e07a1f"), ("bf16", "#8e3b8a")]
ACC = [("native", "o", "-"), ("kahan", "s", "--"), ("df", "^", ":")]
PCOL = dict(PREC)
AMK = {a: (m, l) for a, m, l in ACC}
CONFIGS = [(p, a) for p, _ in PREC for a, _, _ in ACC]
ALAB = {"native": "native", "kahan": "Kahan", "df": "df"}


def load(name):
    p = os.path.join(data, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def f(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", "NA", None) else None


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


def pick(rows, key, N, p, a):
    r = [
        r
        for r in rows
        if r["N"] == N
        and (r["precision"], r["accum"]) == (p, a)
        and (key is None or str(r[key[0]]) == key[1])
        and f(r, "total_s") is not None
    ]
    return r[0] if r else None


def style(p, a):
    m, l = AMK[a]
    return dict(
        color=PCOL[p], marker=m, ls=l, mfc="white" if a != "native" else PCOL[p]
    )


def schema_legend(fig, y=0.98):
    from matplotlib.lines import Line2D

    hp = [Line2D([], [], color=c, lw=1.5) for _, c in PREC]
    ha = [
        Line2D(
            [],
            [],
            color="0.3",
            marker=m,
            ls=l,
            mfc="white" if a != "native" else "0.3",
            ms=3.5,
        )
        for a, m, l in ACC
    ]
    fig.legend(
        hp + ha,
        [p for p, _ in PREC] + [ALAB[a] for a, _, _ in ACC],
        ncol=6,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        handlelength=2.0,
        columnspacing=1.2,
    )


cpu, gpu, mpi, mc = (
    load("cpu_serial.csv"),
    load("gpu.csv"),
    load("mpi.csv"),
    load("multicore.csv"),
)


def most(rows, col):
    v = [int(r[col]) for r in rows if r.get(col)]
    return str(max(v)) if v else "1"


T, P = most(mc, "threads"), most(mpi, "np")
BUILDS = [
    ("serial", cpu, None),
    (f"multicore ({T} threads)", mc, ("threads", T)),
    (f"MPI ({P} ranks)", mpi, ("np", P)),
    ("GPU", gpu, None),
]
W2 = 7.16

# 1. run time vs N: one panel per build, colour = precision, marker = accumulation
fig, axs = plt.subplots(1, 4, figsize=(W2, 2.4), sharey=True)
for ax, (lab, rows, key) in zip(axs, BUILDS):
    for p, a in CONFIGS:
        pts = sorted(
            (int(r["N"]), f(r, "total_s"))
            for r in rows
            if (r["precision"], r["accum"]) == (p, a)
            and (key is None or str(r[key[0]]) == key[1])
            and f(r, "total_s") is not None
        )
        if pts:
            ax.plot(*zip(*pts), ms=3.5, **style(p, a))
    top = 1e7 if lab == "GPU" else 1e6
    ax.set_title(lab, pad=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([t for t in (1e4, 1e5, 1e6, 1e7) if t <= top])
    ax.set_xlim(7e3, top * 1.4)
    ax.set_xlabel("particles per species $N$")
axs[0].set_ylabel("run time (s)")
schema_legend(fig)
save(fig, "fig1_time_vs_N")

# 2. strong scaling at N = 1e6: multicore threads and MPI ranks
fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.62, 2.4), sharey=True)
for ax, (lab, rows, col, xl) in zip(
    axs, (("multicore", mc, "threads", "threads"), ("MPI", mpi, "np", "MPI ranks"))
):
    for p, a in CONFIGS:
        pts = {
            int(r[col]): f(r, "total_s")
            for r in rows
            if r["N"] == "1000000"
            and (r["precision"], r["accum"]) == (p, a)
            and f(r, "total_s") is not None
        }
        if 1 in pts and len(pts) > 1:
            x = sorted(pts)
            ax.plot(x, [pts[1] / pts[k] for k in x], ms=3.5, **style(p, a))
    ax.plot([1, 16], [1, 16], color="0.5", lw=0.6, ls="-.")
    ax.text(10, 12.5, "ideal", color="0.4", fontsize=7, rotation=38, ha="center")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16])
    ax.set_xticklabels(["1", "2", "4", "8", "16"])
    ax.set_yticks([1, 2, 4, 8, 16])
    ax.set_yticklabels(["1", "2", "4", "8", "16"])
    ax.set_title(lab, pad=3)
    ax.set_xlabel(xl)
axs[0].set_ylabel("speed-up")
schema_legend(fig)
save(fig, "fig2_strong_scaling")

# 3. share of run time per phase at N = 1e6, one panel per build
#    colour = phase, hatch = accumulation, brackets = precision
PH = [
    ("sort_s", "sort", "#2a78d6"),
    ("field_s", "field", "#eb6834"),
    ("advance_s", "advance", "#1baf7a"),
    ("r2_s", "$r^2$", "#eda100"),
    ("other", "MPI comm. / other", "#e87ba4"),
]
HATCH = {"native": None, "kahan": "////", "df": "...."}
plt.rcParams["hatch.linewidth"] = 0.6
GAP = 0.7
ypos = {
    (p, a): k * (3 + GAP) + m
    for k, (p, _) in enumerate(PREC)
    for m, (a, _, _) in enumerate(ACC)
}
fig, axs = plt.subplots(2, 2, figsize=(W2, 3.6), sharex=True, sharey=True)
for ax, (lab, rows, key) in zip(axs.ravel(), BUILDS):
    for p, a in CONFIGS:
        r = pick(rows, key, "1000000", p, a)
        if r is None or f(r, "sort_s") is None:
            continue
        tot, left = f(r, "total_s"), 0.0
        known = sum(f(r, k) or 0 for k, *_ in PH[:-1])
        for k, name, col in PH:
            v = tot - known if k == "other" else (f(r, k) or 0)
            w = 100 * max(v, 0) / tot
            ax.barh(
                ypos[(p, a)],
                w,
                left=left,
                color=col,
                hatch=HATCH[a],
                edgecolor="white",
                linewidth=0.5,
                height=0.8,
            )
            left += w
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(max(ypos.values()) + 0.6, -0.6)
    ax.set_yticks([])
    ax.tick_params(axis="y", which="both", left=False, right=False)
    ax.set_title(lab, pad=3)
for ax in axs[:, 0]:
    for k, (p, _) in enumerate(PREC):
        y0, y1 = k * (3 + GAP) - 0.35, k * (3 + GAP) + 2.35
        tr = ax.get_yaxis_transform()
        ax.plot(
            [-0.025, -0.04, -0.04, -0.025],
            [y0, y0, y1, y1],
            color="black",
            lw=0.7,
            transform=tr,
            clip_on=False,
        )
        ax.text(-0.055, (y0 + y1) / 2, p, transform=tr, ha="right", va="center")
for ax in axs[1]:
    ax.set_xlabel("share of run time at $N = 10^6$ (%)")
from matplotlib.patches import Patch

hp = [Patch(facecolor=c, edgecolor="white") for _, _, c in PH]
ha = [Patch(facecolor="0.55", hatch=HATCH[a], edgecolor="white") for a, _, _ in ACC]
fig.tight_layout(h_pad=1.0, w_pad=1.5)
fig.legend(
    hp,
    [n for _, n, _ in PH],
    ncol=5,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.035),
    handlelength=1.4,
    columnspacing=1.2,
)
fig.legend(
    ha,
    [ALAB[a] for a, _, _ in ACC],
    ncol=3,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.99),
    handlelength=1.4,
    columnspacing=1.2,
)
save(fig, "fig3_phases")

# 4. accuracy against cost at N = 1e6, one panel per build (bf16 native left out: its energy is wrong)
fig, axs = plt.subplots(1, 4, figsize=(W2, 2.3), sharey=True)
for ax, (lab, rows, key) in zip(axs, BUILDS):
    ref = pick(rows, key, "1000000", "fp64", "native")
    if ref is None:
        ax.set_title(lab, pad=3)
        continue
    t0 = f(ref, "total_s")
    for p, a in CONFIGS:
        if (p, a) == ("bf16", "native"):
            continue
        r = pick(rows, key, "1000000", p, a)
        if r is not None and f(r, "final_err_pct") is not None:
            st = style(p, a)
            st.pop("ls")
            ax.plot(
                f(r, "total_s") / t0, f(r, "final_err_pct"), ls="none", ms=4.5, **st
            )
    ax.set_title(lab, pad=3)
    ax.set_xlim(0.3, 2.0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("run time / fp64 native")
axs[0].set_ylabel("final energy error (%)")
schema_legend(fig)
save(fig, "fig4_accuracy_vs_time")
