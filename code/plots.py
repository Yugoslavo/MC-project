"""
Figures of the report, all with error bars (1 standard error), from the result files of run_analog.py and run_vr.py.
  fig1_capture     task 1a  Au capture in the target vs the outer radius R of the Bonner cylinder
  fig2_iron        task 1c  activation profile of the iron vs depth (5 reactions, no sphere) + effect of the spheres
  fig3_spectrum    spectrum diagnostic: flux per unit lethargy in the hollow around the target, no sphere vs the 4 spheres
  fig4_detector    task 1b  counts at D per energy band (no sphere vs R = 15) + the difference R - no sphere
  fig5_efficiency  task 2   FOM gain of implicit capture, variance gain of correlated sampling
Figures 4b and 5 need run_vr.py; they are skipped (with a message) if its files are missing.
Colours: validated categorical palette (dataviz skill, light mode), fixed per entity (a configuration keeps its
colour in every figure); every series also has its own marker or line style, and a legend (colour is never alone).
Output: results/figures/<name>.pdf (for the LaTeX report) and .png (quick look).
Run:  python plots.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import geometry as g  # noqa: E402
import tallies as tl  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
NPZ = RESULTS / "npz"                         # raw result arrays (not human-readable)
FIG = RESULTS / "figures"

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]    # validated order (CVD-safe adjacent pairs)
INK, INK2, GRID = "#191919", "#666666", "#e1e0d9"
CONF_COLOR = dict(zip(g.SPHERES, CAT))                              # R -> colour, the same in every figure
CONF_STYLE = dict(zip(g.SPHERES, ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]))
CONF_MARK = dict(zip(g.SPHERES, ["o", "s", "^", "D", "v"]))
REAC_STYLE = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]
REAC_MARK = ["o", "s", "^", "D", "v"]
REAC_LABEL = [r"$^{54}$Fe(n,$\gamma$) $\to$ $^{55}$Fe", r"$^{58}$Fe(n,$\gamma$) $\to$ $^{59}$Fe",
              r"$^{54}$Fe(n,p) $\to$ $^{54}$Mn", r"$^{56}$Fe(n,p) $\to$ $^{56}$Mn", r"Fe(n,$\gamma$), all isotopes"]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 1.5, "lines.markersize": 5,
                     "errorbar.capsize": 2, "savefig.bbox": "tight", "figure.dpi": 130})


def conf_label(R):
    return "no sphere" if R == 0 else f"R = {R:g} cm (Ø {2 * R:g} cm)"


def load(prefix):
    """{R: npz} for results/npz/<prefix>_R<R>.npz, or None if a file is missing."""
    out = {}
    for R in g.SPHERES:
        f = NPZ / f"{prefix}_R{R:g}.npz"
        if not f.exists():
            return None
        out[R] = np.load(f)
    return out


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("  written", FIG / f"{name}.pdf")


# ------------------------------- task 1a ------------------------------------------------------
def fig_capture(A):
    R = np.array(g.SPHERES)
    m = np.array([A[r]["mean"][tl.CAP_TL] for r in g.SPHERES])
    e = np.array([A[r]["err"][tl.CAP_TL] for r in g.SPHERES])
    N = int(A[0.0]["N"])
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.errorbar(R, m, yerr=e, color=CAT[0], marker="o", ms=6, lw=1.5)
    for r, mi, ei in zip(R, m, e):                    # selective direct labels: the relative error of each point
        ax.annotate(f"±{100 * ei / mi:.1f} %", (r, mi), textcoords="offset points", xytext=(6, -10),
                    fontsize=7, color=INK2)
    ax.set_yscale("log")
    ax.set_xticks(R, ["none"] + [f"{r:g}" for r in R[1:]])
    ax.set_xlabel("outer radius R of the PE cylinder [cm]  (inner radius 1.25 cm)")
    ax.set_ylabel("Au captures per source neutron")
    ax.set_title(f"Task 1a: radiative capture in the Au target (analog, N = {N:.0e} per point)", fontsize=9)
    save(fig, "fig1_capture")


# ------------------------------- task 1c ------------------------------------------------------
def fig_iron(A):
    depth = tl.DX * (np.arange(tl.NBIN) + 0.5)                 # bin centres, cm from the BPE/Fe face (x = 45)
    edges = tl.DX * np.arange(tl.NBIN + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.35, 1]})
    prof, perr = tl.iron_profile(A[0.0]["mean"], A[0.0]["err"])
    for j in range(tl.NR):
        a1.stairs(prof[j], edges, color=CAT[j], ls=REAC_STYLE[j], lw=1.5, label=REAC_LABEL[j])
        a1.errorbar(depth, prof[j], yerr=perr[j], fmt="none", ecolor=CAT[j], elinewidth=0.8)
    a1.set_yscale("log")
    a1.set_xlabel("depth in the iron [cm]  (0 = face towards the cavity, x = 45 cm)")
    a1.set_ylabel("reactions per source neutron per cm")
    a1.set_title(f"(a) no sphere, {tl.NBIN} bins of {tl.DX:g} cm, N = {int(A[0.0]['N']):.0e}", fontsize=9)
    a1.legend(fontsize=7, loc="upper right")

    j = tl.NR - 1                                              # Fe(n,g) total: effect of the spheres, ratio per bin
    p0, e0 = prof[j], perr[j]
    for R in g.SPHERES[1:]:
        pR, eR = tl.iron_profile(A[R]["mean"], A[R]["err"])
        ratio = pR[j] / p0
        err = ratio * np.hypot(eR[j] / pR[j], e0 / p0)       # independent runs
        a2.errorbar(depth, ratio, yerr=err, color=CONF_COLOR[R], marker=CONF_MARK[R], ms=3.5, lw=1.0,
                    ls=CONF_STYLE[R], label=conf_label(R))
    a2.axhline(1.0, color=INK2, lw=0.8)
    a2.set_xlabel("depth in the iron [cm]")
    a2.set_ylabel(r"Fe(n,$\gamma$) with sphere / no sphere")
    a2.set_title("(b) effect of the Bonner cylinder", fontsize=9)
    a2.legend(fontsize=7)
    fig.suptitle("Task 1c: activation profile of the iron of the hatch", fontsize=10)
    save(fig, "fig2_iron")


# ------------------------------- spectrum diagnostic ------------------------------------------
def fig_spectrum(A):
    edges = tl.SPEC_EDGES
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    top = 0.0
    for R in g.SPHERES:
        phi, err = tl.spectrum(A[R]["mean"], A[R]["err"])
        top = max(top, float(phi.max()))
        pos = phi > 0                                           # empty bins are not drawn (log axis)
        ax.stairs(np.where(pos, phi, np.nan), edges, color=CONF_COLOR[R], ls=CONF_STYLE[R], lw=1.4,
                  label=conf_label(R))
        ax.fill_between(edges[:-1], np.where(pos, np.maximum(phi - err, phi * 1e-3), np.nan),
                        np.where(pos, phi + err, np.nan), step="post", color=CONF_COLOR[R], alpha=0.18, lw=0)
    for E, txt in ((0.125, "0.125 eV"), (4.9, "Au 4.9 eV"), (10.0, "10 eV")):
        ax.axvline(E, color=INK2, lw=0.7, ls=":")
        ax.text(E * (0.82 if E == 4.9 else 1.2), 0.03, txt, transform=ax.get_xaxis_transform(), fontsize=7,
                color=INK2, rotation=90, va="bottom", ha="right" if E == 4.9 else "left")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-4, 2e7)
    ax.set_ylim(top * 1e-4, top * 3)                            # 4 decades below the highest bin
    ax.set_xlabel("neutron energy E [eV]")
    ax.set_ylabel(r"flux per unit lethargy $E\,\phi(E)$ [cm$^{-1}$ per source neutron]")
    ax.set_title(f"Spectrum diagnostic: spectrum in the hollow around the target (r < {g.R_IN:g} cm), "
                 f"10 bins/decade, N = {int(A[0.0]['N']):.0e}", fontsize=9)
    ax.legend(fontsize=7, loc="upper center", ncol=2)
    save(fig, "fig3_spectrum")


# ------------------------------- task 1b ------------------------------------------------------
def fig_detector(A, D):
    bands = ["E < 0.125 eV\n(ε = 0.9)", "0.125–10 eV\n(ε = 0.1)", "E > 10 eV\n(ε = 0.001)", "total"]
    fig, axes = plt.subplots(1, 2 if D is not None else 1, figsize=(9.6 if D is not None else 5.2, 3.6))
    a1 = axes[0] if D is not None else axes
    width = 0.38
    for k, R in enumerate((0.0, 15.0)):
        m, e = A[R]["mean"], A[R]["err"]
        val = [tl.EFF[b] * m[tl.DET_B + b] for b in range(3)] + [m[tl.DET]]
        err = [tl.EFF[b] * e[tl.DET_B + b] for b in range(3)] + [e[tl.DET]]
        x = np.arange(4) + (k - 0.5) * (width + 0.02)          # small gap between the two bars of a group
        a1.bar(x, np.array(val) * 1e6, width, yerr=np.array(err) * 1e6, color=CONF_COLOR[R],
               hatch=None if k == 0 else "///", edgecolor="white", linewidth=0.5, label=conf_label(R),
               error_kw={"ecolor": INK, "elinewidth": 0.8})
    a1.set_xticks(np.arange(4), bands, fontsize=7)
    a1.set_ylabel(r"counts per source neutron [$10^{-6}$]")
    a1.set_title(f"(a) counts at D by band, N = {int(A[0.0]['N']):.0e}", fontsize=9)
    a1.legend(fontsize=7)

    if D is not None:
        a2 = axes[1]
        R = np.array(g.SPHERES[1:])
        # independent analog runs (production): difference and its error from the two separate runs
        ind = np.array([A[r]["mean"][tl.DET] - A[0.0]["mean"][tl.DET] for r in R])
        ind_e = np.array([np.hypot(A[r]["err"][tl.DET], A[0.0]["err"][tl.DET]) for r in R])
        a2.errorbar(R - 0.25, ind * 1e6, yerr=ind_e * 1e6, fmt="o", color=CAT[0], label=f"independent runs (N = {int(A[0.0]['N']):.0e})")
        sel = D["q"] == 1
        a2.errorbar(D["R"][sel], D["diff"][sel] * 1e6, yerr=D["err"][sel] * 1e6, fmt="s", color=CAT[1],
                    label=f"correlated sampling (N = {int(VR_N):.0e})")
        a2.axhline(0.0, color=INK2, lw=0.8)
        a2.set_xticks(R, [f"{r:g}" for r in R])
        a2.set_xlabel("outer radius R [cm]")
        a2.set_ylabel(r"counts(R) $-$ counts(no sphere) [$10^{-6}$]")
        a2.set_title("(b) effect of the sphere on the counts at D", fontsize=9)
        a2.legend(fontsize=7)
    fig.suptitle("Task 1b: counts at the detector D", fontsize=10)
    save(fig, "fig4_detector")


# ------------------------------- task 2 -------------------------------------------------------
def fig_efficiency(VA, VI, D):
    from run_vr import fom, task_quantities
    names = [q[0] for q in task_quantities(VA[0.0]["mean"], VA[0.0]["err"])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(names))
    for k, R in enumerate(g.SPHERES):
        qa = task_quantities(VA[R]["mean"], VA[R]["err"])
        qi = task_quantities(VI[R]["mean"], VI[R]["err"])
        gain = [fom(mi, ei, float(VI[R]["T"])) / fom(ma, ea, float(VA[R]["T"]))
                if fom(ma, ea, float(VA[R]["T"])) > 0 else np.nan for (_, ma, ea), (_, mi, ei) in zip(qa, qi)]
        a1.plot(x + (k - 2) * 0.12, gain, ls="none", marker=CONF_MARK[R], color=CONF_COLOR[R], ms=5,
                label=conf_label(R))
    a1.axhline(1.0, color=INK2, lw=0.8)
    a1.text(len(names) - 0.6, 1.03, "no gain", fontsize=7, color=INK2, ha="right", va="bottom")
    a1.set_yscale("log")
    a1.set_xticks(x, [n.replace(" (1", "\n(1") for n in names], fontsize=6.5, rotation=30, ha="right")
    a1.set_ylabel("FOM(implicit) / FOM(analog)")
    a1.set_title(f"(a) implicit capture + roulette, N = {int(VR_N):.0e}", fontsize=9)
    a1.legend(fontsize=6.5, ncol=1)

    R = np.array(g.SPHERES[1:])
    for q, qname, col, mk in ((0, "Au capture", CAT[0], "o"), (1, "counts at D", CAT[1], "s")):
        sel = D["q"] == q
        a2.plot(D["R"][sel], (D["err_ind"][sel] / D["err"][sel]) ** 2, marker=mk, color=col, label=qname)
    a2.axhline(1.0, color=INK2, lw=0.8)
    a2.set_yscale("log")
    a2.set_xticks(R, [f"{r:g}" for r in R])
    a2.set_xlabel("outer radius R [cm]")
    a2.set_ylabel(r"variance gain on X(R) $-$ X(no sphere)")
    a2.set_title("(b) correlated sampling: Var(independent) / Var(correlated)", fontsize=9)
    a2.legend(fontsize=6.5)
    fig.suptitle("Task 2: efficiency of the variance-reduction techniques", fontsize=10)
    save(fig, "fig5_efficiency")


VR_N = 0.0      # histories per configuration of the run_vr.py runs (set in main)


def main():
    global VR_N
    FIG.mkdir(parents=True, exist_ok=True)
    A = load("analog")
    if A is None:
        raise SystemExit("missing results/npz/analog_R*.npz: run python run_analog.py first")
    VA, VI = load("vr_analog"), load("vr_implicit")
    dfile = NPZ / "vr_differences.npz"
    D = np.load(dfile) if dfile.exists() else None
    if VA is not None:
        VR_N = float(VA[0.0]["N"])
    fig_capture(A)
    fig_iron(A)
    fig_spectrum(A)
    fig_detector(A, D)
    if VA is not None and VI is not None and D is not None:
        fig_efficiency(VA, VI, D)
    else:
        print("  run_vr.py results missing: fig4 (b) and fig5 skipped")


if __name__ == "__main__":
    main()
