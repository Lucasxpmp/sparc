#!/usr/bin/env python3
"""Plots and animation of one SPARC run.

usage: python3 viz/visualize.py [output_dir] [dest_dir]
default dest_dir: viz/runs/<run name>/, e.g. viz/runs/sparc_serial_fp32_kahan_N100000/
reads  output_dir/simulation_output_<species>.txt           (always written)
       output_dir/positions_<species>_step_<n>.bin          (run with -p)
       output_dir/energy_<species>_step_<n>.bin             (run with -e)
       output_dir/run.log                                   (optional: the console output, for the run summary)
writes dest_dir/energy, radial, snapshots, spectrum (.png and .pdf), expansion.gif and <run name>.html
       (run name sparc_run when run.log is missing)
"""

import base64
import csv
import json
import glob
import io
import os
import re
import struct
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation, font_manager

src = sys.argv[1] if len(sys.argv) > 1 else "output"

serif = [
    f
    for f in (
        "Times New Roman",
        "TeX Gyre Termes",
        "Liberation Serif",
        "STIXGeneral",
        "DejaVu Serif",
    )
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
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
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
SPECIES_COL = {"electron": "#2a78d6", "proton": "#eb6834"}
RAMPS = {
    "electron": [
        "#cde2fb",
        "#9ec5f4",
        "#6da7ec",
        "#3987e5",
        "#256abf",
        "#184f95",
        "#0d366b",
    ],
    "proton": [
        "#fde0cf",
        "#f9bf9f",
        "#f49b6e",
        "#eb6834",
        "#c9531f",
        "#a03f14",
        "#76300f",
    ],
}
RAMP = RAMPS["electron"]


STYLE = {"electron": ("o", "-"), "proton": ("s", "--")}


def col(sp):
    return SPECIES_COL.get(sp, "#1baf7a")


def sty(sp):
    return STYLE.get(sp, ("^", ":"))


def read_series(path):
    rows = list(csv.reader(open(path)))[1:]
    t = np.array([float(r[0]) for r in rows])
    e = np.array([float(r[1]) for r in rows])
    r2 = np.array([float(r[2]) for r in rows])
    return t, e, r2


def read_values(path):
    with open(path, "rb") as f:
        step, n = struct.unpack("ii", f.read(8))
        v = np.frombuffer(f.read(8 * n), dtype=np.float64)
    return step, v


def read_positions(path):
    with open(path, "rb") as f:
        step, n = struct.unpack("ii", f.read(8))
        xyz = np.frombuffer(f.read(24 * n), dtype=np.float64).reshape(3, n)
    return step, xyz


series = {}
for p in sorted(glob.glob(os.path.join(src, "simulation_output_*.txt"))):
    series[re.search(r"simulation_output_(.+)\.txt", p).group(1)] = read_series(p)
if not series:
    sys.exit(f"no simulation_output_*.txt in {src}")

snaps = {}
for p in glob.glob(os.path.join(src, "positions_*_step_*.bin")):
    m = re.search(r"positions_(.+)_step_(\d+)\.bin", p)
    snaps.setdefault(m.group(1), []).append((int(m.group(2)), p))
for sp in snaps:
    snaps[sp].sort()
ORDER = {"electron": 0, "proton": 1}
species = sorted(series, key=lambda sp: (ORDER.get(sp, 2), sp))
snaps = {sp: snaps[sp] for sp in species if sp in snaps}
spec = {}
for p in glob.glob(os.path.join(src, "energy_*_step_*.bin")):
    m = re.search(r"energy_(.+)_step_(\d+)\.bin", p)
    spec.setdefault(m.group(1), []).append((int(m.group(2)), p))
spec = {sp: sorted(spec[sp]) for sp in species if sp in spec}
written = []


def run_summary():
    info = {}
    log = os.path.join(src, "run.log")
    if os.path.exists(log):
        pats = {
            "Build": r"^exec\s*:\s*(\S+)",
            "MPI ranks": r"^ranks\s*:\s*(\d+)",
            "Precision": r"^precision\s*:\s*(\S+)",
            "Accumulation": r"^accum\s*:\s*(\S+)",
            "Memory pool": r"^mempool\s*:\s*(\S+)",
            "Energy model": r"^energy\s*:\s*(\S+)",
            "Input file": r"^input\s*:\s*(\S+)",
            "Particles per species": r"^Particles per species:\s*(\d+)",
            "Sphere radius R": r"^dt = [0-9.eE+-]+, R = ([0-9.eE+-]+)",
            "Time step dt": r"^dt = ([0-9.eE+-]+)",
            "Time steps": r"^Time steps:\s*(\d+)",
            "End time": r"tend = ([0-9.eE+-]+)",
            "Initial energy": r"^Initial energy:\s*(\S+)",
            "Run time (s)": r"Total run time:\s*([0-9.]+)",
        }
        text = open(log).read()
        for k, pat in pats.items():
            m = re.search(pat, text, re.M)
            if m:
                info[k] = m.group(1)
        errs = re.findall(r"Energy error:\s*([0-9.eE+-]+) %", text)
        if errs:
            info["Final energy error (%)"] = errs[-1]
    if "Input file" in info:
        info["Input file"] = os.path.basename(info["Input file"])
    info["Species"] = ", ".join(species)
    t = series[species[0]][0]
    if "Time step dt" in info and len(t) > 1:
        info["Save interval (steps)"] = str(
            int(round((t[1] - t[0]) / float(info["Time step dt"])))
        )
    info["Final outermost radius"] = "%.4g" % max(
        np.sqrt(series[sp][2][-1]) for sp in species
    )
    order = [
        "Build",
        "MPI ranks",
        "Precision",
        "Accumulation",
        "Memory pool",
        "Energy model",
        "Input file",
        "Species",
        "Particles per species",
        "Sphere radius R",
        "Time step dt",
        "Time steps",
        "End time",
        "Save interval (steps)",
        "Initial energy",
        "Final energy error (%)",
        "Final outermost radius",
        "Run time (s)",
    ]
    return {k: info[k] for k in order if k in info}


summary = run_summary()
tag = [summary.get(k) for k in ("Build", "Precision", "Accumulation")]
if all(tag):
    ranks = summary.get("MPI ranks", "1")
    n = summary.get("Particles per species")
    run_name = (
        "sparc_"
        + "_".join(tag)
        + (f"_np{ranks}" if ranks != "1" else "")
        + (f"_N{n}" if n else "")
    )
else:
    run_name = "sparc_run"
dst = (
    sys.argv[2]
    if len(sys.argv) > 2
    else os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", run_name)
)
os.makedirs(dst, exist_ok=True)
try:
    tend = float(summary["Time steps"]) * float(summary["Time step dt"])
except (KeyError, ValueError):
    tend = None


svg_data = {}


def save(fig, name):
    fig.savefig(os.path.join(dst, name))
    fig.savefig(os.path.join(dst, name[:-4] + ".pdf"))
    if name in ("energy.png", "radial.png", "spectrum.png"):
        buf = io.BytesIO()
        fig.savefig(buf, format="svg")
        svg_data[name] = buf.getvalue()
    plt.close(fig)
    written.append(name)
    print("wrote", name)


# 1. energy error and cloud size over time (two panels, one quantity each)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 2.3))
t0 = None
etot = None
for sp in species:
    t, e, r2 = series[sp]
    etot = e if etot is None else etot[: len(e)] + e[: len(etot)]
    t0 = t
    mk, ls = sty(sp)
    a2.plot(
        t,
        np.sqrt(r2),
        color=col(sp),
        marker=mk,
        ls=ls,
        ms=3,
        markevery=max(1, len(t) // 10),
        mfc="white" if ls != "-" else col(sp),
        label=sp,
    )
err = 100 * np.abs(etot - etot[0]) / etot[0]
a1.plot(t0[1:], err[1:], color="0.2", marker="o", ms=3, markevery=max(1, len(t0) // 10))
a1.set_ylim(0, 0.02 if err[1:].max() <= 0.02 else None)
a1.set_xlabel("time")
a1.set_ylabel(r"$|E - E_0|\,/\,E_0$ (%)")
a1.set_title("total energy error", pad=3)
a2.set_xlabel("time")
a2.set_ylabel(r"$r_{\max}$ (units of $R$)")
a2.set_title("radius of the outermost particle", pad=3)
a2.legend(loc="upper left")
if tend:
    a1.set_xlim(0, tend)
    a2.set_xlim(0, tend)
save(fig, "energy.png")

if not snaps:
    print("no positions_*.bin found: run with -p for the radial and snapshot plots")
else:
    # 2. radial distribution n(r) at the saved steps, all species in one panel, light to dark in time
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    rmax = max(
        np.sqrt((read_positions(snaps[sp][-1][1])[1] ** 2).sum(0)).max() for sp in snaps
    )
    bins = np.linspace(0, rmax * 1.02, 40)
    handles, labels, first, last = [], [], None, None
    for sp in snaps:
        sel = snaps[sp]
        pick = (
            sel
            if len(sel) <= len(RAMP)
            else [sel[int(round(k))] for k in np.linspace(0, len(sel) - 1, len(RAMP))]
        )
        ramp = RAMPS.get(sp, RAMP)[-len(pick) :]
        mk, ls = sty(sp)
        for c, (step, p) in zip(ramp, pick):
            _, xyz = read_positions(p)
            r = np.sqrt((xyz**2).sum(0))
            h, edges = np.histogram(r, bins=bins)
            shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
            ax.plot(
                0.5 * (edges[1:] + edges[:-1]),
                h / shell / len(r),
                color=c,
                ls=ls,
                lw=0.9,
            )
        first, last = pick[0][0], pick[-1][0]
        handles.append(Line2D([], [], color=ramp[len(ramp) // 2], ls=ls, lw=1.2))
        labels.append(sp)
    ax.set_ylim(0, max(0.3, ax.get_ylim()[1]) if ax.get_ylim()[1] > 0.3 else 0.3)
    ax.set_xlim(0, rmax * 1.02)
    ax.set_xlabel(r"$r$ (units of $R$)")
    ax.set_ylabel(r"$n(r)\,/\,N$")
    ax.set_title("radial density", pad=3)
    ax.legend(
        handles,
        labels,
        loc="upper right",
        title=f"light = step {first}, dark = step {last}",
        title_fontsize=6,
    )
    save(fig, "radial.png")

    # 3. snapshots: x-y projection at four times, all species on the same axes
    from matplotlib.lines import Line2D

    rng = np.random.default_rng(0)
    steps = sorted(set.intersection(*[set(s for s, _ in snaps[sp]) for sp in snaps]))
    paths = {sp: dict(snaps[sp]) for sp in snaps}
    lim = 1.05 * max(
        max(np.abs(read_positions(paths[sp][steps[-1]])[1][:2]).max(), 1.0)
        for sp in snaps
    )
    sub = {}
    for sp in snaps:
        n = read_positions(paths[sp][steps[0]])[1].shape[1]
        sub[sp] = rng.choice(n, min(2500, n), replace=False)
    handles = [
        Line2D([], [], ls="none", marker="o", ms=4, color=col(sp)) for sp in snaps
    ]
    ncol = 4
    idx = [steps[int(round(k))] for k in np.linspace(0, len(steps) - 1, ncol)]
    fig, axs = plt.subplots(1, ncol, figsize=(7.16, 2.1), sharey=True)
    for ax, step in zip(axs, idx):
        for sp in snaps:
            _, xyz = read_positions(paths[sp][step])
            ax.scatter(
                xyz[0, sub[sp]],
                xyz[1, sub[sp]],
                s=0.4,
                color=col(sp),
                alpha=0.5,
                linewidths=0,
            )
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(f"step {step}", pad=2)
        ax.set_xlabel("$x$")
        ax.tick_params(labelsize=6)
    axs[0].set_ylabel("$y$")
    axs[-1].legend(
        handles,
        list(snaps),
        loc="upper right",
        fontsize=6,
        handletextpad=0.2,
        borderaxespad=0.3,
    )
    save(fig, "snapshots.png")

    # 4. animation of the x-y projection, all species on the same axes
    plt.rcParams["savefig.bbox"] = None
    fig, ax = plt.subplots(figsize=(5.2, 5.4), dpi=90)
    dots = {
        sp: ax.scatter([], [], s=1.6, color=col(sp), alpha=0.5, linewidths=0)
        for sp in snaps
    }
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.legend(handles, list(snaps), loc="upper right")
    title = ax.set_title("", pad=3)
    fig.tight_layout()

    def frame(i):
        for sp in snaps:
            _, xyz = read_positions(paths[sp][steps[i]])
            dots[sp].set_offsets(np.c_[xyz[0, sub[sp]], xyz[1, sub[sp]]])
        title.set_text(f"step {steps[i]}")
        return list(dots.values())

    gap = steps[1] - steps[0] if len(steps) > 1 else 1
    stride = max(1, round(50 / gap))
    gif_idx = list(range(0, len(steps), stride))
    if gif_idx[-1] != len(steps) - 1:
        gif_idx.append(len(steps) - 1)
    anim = animation.FuncAnimation(
        fig, lambda k: frame(gif_idx[k]), frames=len(gif_idx), interval=400, blit=False
    )
    anim.save(
        os.path.join(dst, "expansion.gif"),
        writer=animation.PillowWriter(fps=2.5),
        dpi=150,
    )
    plt.close(fig)
    written.append("expansion.gif")
    print("wrote expansion.gif")

# 5. kinetic energy spectrum dN/dE at the saved steps, one panel per species, light to dark in time
if spec:
    from matplotlib.lines import Line2D

    fig, axs = plt.subplots(1, len(spec), figsize=(3.5 * len(spec), 2.6), squeeze=False)
    for ax, sp in zip(axs[0], spec):
        sel = [x for x in spec[sp] if x[0] > 0]
        if not sel:
            continue
        pick = (
            sel
            if len(sel) <= len(RAMP)
            else [sel[int(round(k))] for k in np.linspace(0, len(sel) - 1, len(RAMP))]
        )
        ramp = RAMPS.get(sp, RAMP)[-len(pick) :]
        emax = read_values(pick[-1][1])[1].max()
        bins = np.linspace(0, emax * 1.02, 40)
        peaks = []
        for c, (step, p) in zip(ramp, pick):
            _, ke = read_values(p)
            h, edges = np.histogram(ke, bins=bins)
            d = h / np.diff(edges) / len(ke)
            peaks.append(d.max())
            ax.plot(0.5 * (edges[1:] + edges[:-1]), d, color=c, ls=sty(sp)[1], lw=0.9)
        ax.set_xlim(0, emax * 1.02)
        ax.set_ylim(0, 1.15 * max(peaks[1:] if len(peaks) > 1 else peaks))
        ax.set_xlabel("kinetic energy per particle")
        ax.set_ylabel(r"$(1/N)\,dN/dE$")
        ax.set_title(sp, pad=3)
        ax.legend(
            [
                Line2D([], [], color=ramp[0], lw=1.2),
                Line2D([], [], color=ramp[-1], lw=1.2),
            ],
            [f"step {pick[0][0]}", f"step {pick[-1][0]}"],
            loc="upper right",
        )
    fig.tight_layout()
    save(fig, "spectrum.png")

# 6. one self-contained HTML page with everything embedded
captions = {
    "energy.png": "Left: relative deviation of the total energy (sum over species) from its initial value, |E(t) - E0| / E0. Right: radius of the outermost particle of each species (electrons solid, protons dashed), in units of the initial radius R.",
    "radial.png": "Radial number density n(r)/N of each species at the saved steps (electrons solid, protons dashed); the line shade darkens with time. A uniform sphere of radius R gives n = 3/(4 pi) = 0.239.",
    "snapshots.png": "Particle positions projected on the x-y plane at four saved steps, all species on the same axes; 2500 particles per species are drawn.",
    "spectrum.png": "Kinetic energy distribution (1/N) dN/dE of each species at the saved steps (step 0, where all particles are at rest, is left out); the line shade darkens with time. The vertical axis is scaled to the later steps, so the earliest, narrowest distribution may extend above it. Energies in the units of the simulation output.",
    "expansion.gif": "",
}


viewer = ""
if snaps:
    steps3 = sorted(set.intersection(*[set(s_ for s_, _ in snaps[sp]) for sp in snaps]))
    paths3 = {sp: dict(snaps[sp]) for sp in snaps}
    lim3 = 1.02 * max(
        np.abs(read_positions(paths3[sp][steps3[-1]])[1]).max() for sp in snaps
    )
    rmax3 = max(
        np.sqrt((read_positions(paths3[sp][st])[1] ** 2).sum(0)).max()
        for sp in snaps
        for st in (steps3[0], steps3[-1])
    )
    rng3 = np.random.default_rng(1)
    blocks = []
    for sp in snaps:
        n = read_positions(paths3[sp][steps3[0]])[1].shape[1]
        pick = np.sort(rng3.choice(n, min(2000, n), replace=False))
        q = np.empty((len(steps3), 3, len(pick)), dtype=np.int16)
        for k, st in enumerate(steps3):
            xyz = read_positions(paths3[sp][st])[1][:, pick]
            q[k] = np.clip(np.round(xyz / lim3 * 32767), -32767, 32767)
        blocks.append(
            '{"name":"%s","color":"%s","n":%d,"data":"%s"}'
            % (sp, col(sp), len(pick), base64.b64encode(q.tobytes()).decode())
        )
    viewer = """<figure class="viewer"><div class="controls">
<button id="play">Pause</button>
<button id="colour">Colour: species</button>
<input id="slider" type="range" min="0" max="%d" value="0" step="1" aria-label="saved step">
<span id="steplabel"></span>
<span id="rkey" hidden>r = 0 <span class="bar"></span> %.2f R</span></div>
<div class="views"><canvas id="cv2" aria-label="x-y projection"></canvas><canvas id="cv" aria-label="3D particle view"></canvas></div>
<figcaption>Particle positions at every saved step, 2000 particles per species (electrons blue, protons orange). Left: projection on the x-y plane. Right: 3D view, drag to rotate and scroll to zoom. The slider and the buttons control both views; the colour button switches between colouring by species and by distance from the centre (dark = far). Axes and box span &plusmn;%.2f R.</figcaption></figure>
<script>
const SP=[%s], STEPS=%s, LIM=%.6f, RMAX=%.6f;
const FR=STEPS.length;
SP.forEach(s=>{const b=atob(s.data),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);s.q=new Int16Array(u.buffer);});
const cv=document.getElementById('cv'),cx=cv.getContext('2d'),cv2=document.getElementById('cv2'),c2=cv2.getContext('2d');
const sl=document.getElementById('slider'),lb=document.getElementById('steplabel'),pb=document.getElementById('play');
let yaw=0.6,pitch=0.35,zoom=1.0,frame=0,playing=true,drag=null,byR=false;
const DARK=window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches;
const RAMP=DARK?['#184f95','#256abf','#3987e5','#6da7ec','#9ec5f4','#cde2fb']:['#9ec5f4','#6da7ec','#3987e5','#256abf','#184f95','#0d366b'];
function pc(s,o,i){if(!byR)return s.color;const x=s.q[o+i]/32767,y=s.q[o+s.n+i]/32767,z=s.q[o+2*s.n+i]/32767;
 const k=Math.min(RAMP.length-1,Math.floor(Math.sqrt(x*x+y*y+z*z)*LIM/RMAX*RAMP.length));return RAMP[k];}
document.querySelector('#rkey .bar').style.background='linear-gradient(90deg,'+RAMP.join(',')+')';
const dpr=window.devicePixelRatio||1;
function fit(){for(const c of [cv,cv2]){const w=c.clientWidth;c.width=w*dpr;c.height=w*dpr;}}
function css(v){return getComputedStyle(document.body).getPropertyValue(v);}
function proj(x,y,z){const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
 const X=cy*x+sy*z, Z1=-sy*x+cy*z, Y=cp*y-sp*Z1, Z=sp*y+cp*Z1;
 const f=6/(6+Z), s=Math.min(cv.width,cv.height)*0.25*zoom;return [cv.width/2+X*f*s, cv.height/2-Y*f*s];}
function draw3(){cx.fillStyle=css('--card');cx.fillRect(0,0,cv.width,cv.height);
 cx.strokeStyle=css('--line');cx.lineWidth=dpr;const c=[-1,1],E=[];
 for(const a of c)for(const b of c){E.push([[a,b,-1],[a,b,1]],[[a,-1,b],[a,1,b]],[[-1,a,b],[1,a,b]]);}
 cx.beginPath();for(const [p,q] of E){const A=proj(...p),B=proj(...q);cx.moveTo(A[0],A[1]);cx.lineTo(B[0],B[1]);}cx.stroke();
 const r=2*dpr;SP.forEach(s=>{cx.fillStyle=s.color;cx.globalAlpha=0.55;const o=frame*3*s.n;
  for(let i=0;i<s.n;i++){const P=proj(s.q[o+i]/32767,s.q[o+s.n+i]/32767,s.q[o+2*s.n+i]/32767);if(byR)cx.fillStyle=pc(s,o,i);cx.fillRect(P[0]-r/2,P[1]-r/2,r,r);}});cx.globalAlpha=1;}
function draw2(){const W=cv2.width,H=cv2.height,m=0.11*W,a=W-1.6*m;c2.fillStyle=css('--card');c2.fillRect(0,0,W,H);
 const X0=1.25*m,Y0=0.35*m,sx=v=>X0+(v+1)/2*a,sy=v=>Y0+(1-v)/2*a;
 c2.strokeStyle=css('--line');c2.lineWidth=dpr;c2.strokeRect(X0,Y0,a,a);
 c2.fillStyle=css('--muted');c2.font=(12*dpr)+'px Georgia, serif';c2.textAlign='center';
 const tk=Math.max(0.5,Math.round(LIM/2*2)/2);for(let t=-Math.floor(LIM/tk)*tk;t<=LIM+1e-9;t+=tk){const u=t/LIM;
  c2.beginPath();c2.moveTo(sx(u),Y0+a);c2.lineTo(sx(u),Y0+a+5*dpr);c2.moveTo(X0,sy(u));c2.lineTo(X0-5*dpr,sy(u));c2.stroke();
  c2.fillText(t.toFixed(1),sx(u),Y0+a+18*dpr);c2.textAlign='right';c2.fillText(t.toFixed(1),X0-8*dpr,sy(u)+4*dpr);c2.textAlign='center';}
 c2.fillText('x',X0+a/2,Y0+a+36*dpr);c2.fillText('y',X0-40*dpr,Y0+a/2);
 const r=2*dpr;SP.forEach(s=>{c2.fillStyle=s.color;c2.globalAlpha=0.55;const o=frame*3*s.n;
  for(let i=0;i<s.n;i++){if(byR)c2.fillStyle=pc(s,o,i);c2.fillRect(sx(s.q[o+i]/32767)-r/2,sy(s.q[o+s.n+i]/32767)-r/2,r,r);}});c2.globalAlpha=1;}
function draw(){draw2();draw3();lb.textContent='step '+STEPS[frame];sl.value=frame;}
cv.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId);});
cv.addEventListener('pointermove',e=>{if(!drag)return;yaw-=(e.clientX-drag[0])*0.01;pitch=Math.max(-1.5,Math.min(1.5,pitch-(e.clientY-drag[1])*0.01));drag=[e.clientX,e.clientY];draw3();});
cv.addEventListener('pointerup',()=>drag=null);
cv.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(0.3,Math.min(5,zoom*Math.exp(-e.deltaY*0.001)));draw3();},{passive:false});
sl.addEventListener('input',()=>{frame=+sl.value;draw();});
pb.addEventListener('click',()=>{playing=!playing;pb.textContent=playing?'Pause':'Play';});
const cb=document.getElementById('colour'),rk=document.getElementById('rkey');
cb.addEventListener('click',()=>{byR=!byR;cb.textContent=byR?'Colour: radius':'Colour: species';rk.hidden=!byR;draw();});
window.addEventListener('resize',()=>{fit();draw();});
let last=0;function tick(t){if(playing&&t-last>150){frame=(frame+1)%%FR;last=t;draw();}requestAnimationFrame(tick);}
fit();draw();requestAnimationFrame(tick);
</script>""" % (
        len(steps3) - 1,
        rmax3,
        lim3,
        ",".join(blocks),
        json.dumps(steps3),
        lim3,
        rmax3,
    )

rows = "".join(
    f'<div><span class="k">{k}</span><span class="v">{v}</span></div>'
    for k, v in summary.items()
)
build = summary.get("Build", "unknown build")
prec = summary.get("Precision", "")
acc = summary.get("Accumulation", "")
subtitle = "SPARC final, " + ", ".join(x for x in (build, prec, acc) if x)
if "run.log" not in os.listdir(src):
    subtitle += " (no run.log found: build and precision not recorded)"
items = []
for name in [w for w in written if not w.endswith(".gif")]:
    if name in svg_data:
        raw, mime = svg_data[name], "image/svg+xml"
    else:
        raw, mime = open(os.path.join(dst, name), "rb").read(), "image/png"
    data = base64.b64encode(raw).decode()
    items.append(
        f'<figure><img src="data:{mime};base64,{data}" alt="{name}"><figcaption>{captions[name]}</figcaption></figure>'
    )
html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SPARC run summary</title>
<style>
:root {{ --bg:#fcfcfb; --fg:#1f1f1e; --muted:#5f5e5a; --card:#ffffff; --line:#e3e2dc; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#1a1a19; --fg:#f0efec; --muted:#c3c2b7; --card:#242423; --line:#3a3a38; }} }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 Georgia, "Times New Roman", serif; }}
main {{ max-width:980px; margin:0 auto; padding:24px 16px 48px; }}
h1 {{ font-size:24px; margin:0 0 4px; }} p.sub {{ color:var(--muted); margin:0 0 24px; }}
figure {{ margin:0 0 24px; padding:16px; background:var(--card); border:1px solid var(--line); border-radius:8px; }}
figure img {{ width:100%; height:auto; background:#fff; border-radius:4px; }}
figcaption {{ color:var(--muted); font-size:13px; margin-top:8px; }}
.facts {{ display:grid; grid-template-columns:1fr 1fr; column-gap:32px; margin:0 0 24px; font-size:14px; }}
.facts div {{ display:flex; justify-content:space-between; gap:16px; padding:3px 0; border-bottom:1px solid var(--line); }}
.facts .k {{ color:var(--muted); }}
.facts .v {{ text-align:right; }}
@media (max-width:720px) {{ .facts {{ grid-template-columns:1fr; }} }}
.views {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
@media (max-width:720px) {{ .views {{ grid-template-columns:1fr; }} }}
.viewer canvas {{ width:100%; height:auto; aspect-ratio:1; display:block; border-radius:4px; }}
#cv {{ touch-action:none; cursor:grab; }}
.controls {{ display:flex; gap:12px; align-items:center; margin-bottom:8px; font-size:14px; }}
.controls input {{ flex:1; }}
#rkey {{ display:flex; align-items:center; gap:6px; color:var(--muted); }}
#rkey[hidden] {{ display:none; }}
#rkey .bar {{ display:inline-block; width:90px; height:10px; border-radius:2px; }}
.controls button {{ font:inherit; padding:4px 12px; border:1px solid var(--line); background:var(--bg); color:var(--fg); border-radius:4px; cursor:pointer; }}
</style></head><body><main>
<h1>SPARC run summary</h1>
<p class="sub">{subtitle}</p>
<div class="facts">{rows}</div>
{"".join(items)}
{viewer}
</main></body></html>
"""
page = run_name + ".html"
open(os.path.join(dst, page), "w").write(html)
print("wrote", page)
