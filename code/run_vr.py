"""
Variance-reduction runs and their efficiency (task 2), with the two techniques chosen:
  implicit capture + Russian roulette [MC Ch4 p.45, p.18]   and   correlated sampling [MC Ch2 p.12-14].
Three modes, each on the 5 configurations (R = 0, 3.5, 6, 8.5, 15 cm):
  analog       no VR, same N, same session   -> reference FOM measured in the same machine conditions
  implicit     implicit capture alone        -> FOM of each task quantity vs the analog runs (run_analog.py), and the
                                                 unbiasedness check z = (mean_VR - mean_analog) / sqrt(err_VR^2 + err_an^2)
  correlated   correlated sampling (analog)  -> differences "sphere - no sphere" history by history, and the variance
                                                 gain over independent runs
Why differences: task 1b compares the counts at D without the sphere and with the largest one; independent runs
cannot resolve that difference (review 2026-11-30 §3). Correlated sampling makes the two estimates positively
correlated, Var(X_R - X_0) = Var X_R + Var X_0 - 2 cov(X_R, X_0)  [MC Ch2 p.12-14].
FOM = 1 / (rel^2 T)  [MC Ch1 p.15, Ch4 p.24]; for a difference, T = time of both runs.
Needs the analog results (python run_analog.py first).
Output: results/npz/vr_<mode>_R<R>.npz, results/npz/vr_differences.npz and results/vr_summary.txt.
Run:  python run_vr.py [N]      (N histories per configuration and mode, default 2e6; e.g. python run_vr.py 1e5)
"""
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import geometry as g
import source as s
import tallies as tl
import transport as tr

RESULTS = Path(__file__).resolve().parent.parent / "results"
NPZ = RESULTS / "npz"                         # raw result arrays (not human-readable)
MODES = {"analog": (False, False), "implicit": (True, False), "correlated": (False, True)}
# (implicit, correlated). "analog" is re-run here only for its time: the machine speed varies between sessions
# (41-70 k histories/s for the same test), so the FOMs are compared on runs made in the same conditions.
SEED_CORR = 1_000_000          # correlated mode: history i is seeded with SEED_CORR + i in every configuration
SEED_IND = 777                 # implicit mode: one independent seed per configuration (SEED_IND + k)
KEEP = np.array([tl.CAP_TL, tl.DET])          # per-history scores kept for the differences: Au capture, counts at D
KEEP_NAMES = ["Au capture (1a)", "counts at D (1b)"]


@njit(cache=True)
def run_keep(n, R_sph, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT, implicit, correlated, seed0, keep_idx):
    """Like transport.run, and also keeps the per-history scores keep_idx (needed for the correlated differences)."""
    T1, T2 = np.zeros(tl.NT), np.zeros(tl.NT)
    keep = np.zeros((n, len(keep_idx)))
    fates = np.zeros(3)
    h = np.zeros((tr.NREG, tr.NQ))
    t = np.zeros(tl.NT)
    for i in range(n):
        if correlated:
            np.random.seed(seed0 + i)
        h[:, :] = 0.0
        t[:] = 0.0
        fates[tr.history(R_sph, g.R_T, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT, h, t, implicit)] += 1.0
        T1 += t
        T2 += t * t
        for j in range(len(keep_idx)):
            keep[i, j] = t[keep_idx[j]]
    return T1, T2, keep, fates


def rel(m, e):
    return e / abs(m) if m != 0 else np.inf


def fom(m, e, T):
    r = rel(m, e)
    return 1.0 / (r * r * T) if 0 < r < np.inf else 0.0


def task_quantities(mean, err):
    """(name, value, error) of the quantities compared in task 2."""
    prof, perr = tl.iron_profile(mean, err)
    tots, tots_e = tl.iron_totals(mean, err)
    q = [("Au capture (1a)", mean[tl.CAP_TL], err[tl.CAP_TL]),
         ("counts at D (1b)", mean[tl.DET], err[tl.DET])]
    for j in (0, 3, 4):                                   # Fe54(n,g), Fe56(n,p), Fe(n,g) total: whole iron, last bin
        name = tl.REACTIONS[j]
        q.append((f"{name} (1c, 10 cm)", tots[j], tots_e[j]))
        q.append((f"{name} (1c, last bin)", prof[j, -1], perr[j, -1]))
    return q


def main():
    n = int(float(sys.argv[1])) if len(sys.argv) > 1 else 2_000_000
    analog = {}
    for R in g.SPHERES:
        f = NPZ / f"analog_R{R:g}.npz"
        if not f.exists():
            raise SystemExit(f"missing {f}: run python run_analog.py first")
        analog[R] = np.load(f)
    E_tab, F_tab = s.cdf_table()
    MATS, REG_MAT, LEV, ACT_E, ACT = tr.load_tables()
    for imp, cor in MODES.values():                           # compile outside the timing
        run_keep(50, 0.0, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT, imp, cor, 0, KEEP)

    res: dict[str, dict[float, dict[str, Any]]] = {}
    for mode, (imp, cor) in MODES.items():
        res[mode] = {}
        for k, R in enumerate(g.SPHERES):
            if not cor:
                s.seed(SEED_IND + 10 * k + (1 if imp else 0))
            t0 = time.time()
            T1, T2, keep, fates = run_keep(n, R, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT, imp, cor, SEED_CORR, KEEP)
            T = time.time() - t0
            mean, err = tr.stats(T1, T2, n)
            res[mode][R] = {"R": R, "N": n, "T": T, "T1": T1, "T2": T2, "mean": mean, "err": err, "fates": fates,
                            "keep": keep}
            arrays: dict[str, Any] = {key: np.asarray(val) for key, val in res[mode][R].items() if key != "keep"}
            np.savez(NPZ / f"vr_{mode}_R{R:g}.npz", **arrays)
            print(f"{mode:10s} R = {R:4.1f}: {n:.1e} histories in {T:5.0f} s, killed by roulette "
                  f"{fates[2] / n:.3f}", flush=True)

    diffs: dict[str, Any] = differences(res)                           # Any: see run_analog.py (Pylance, savez)
    np.savez(NPZ / "vr_differences.npz", **diffs)                  # for plots.py
    text = summary(res, analog)
    print("\n" + text)
    (RESULTS / "vr_summary.txt").write_text(text + "\n", encoding="utf-8")
    print("\nwritten", RESULTS / "vr_summary.txt")


def differences(res):
    """Correlated differences X(R) - X(no sphere) of the mode "correlated" (rows: R x quantity).
    Arrays: R, q (index in KEEP), diff, err (history by history), err_ind (if the runs were independent),
    T (time of the two runs)."""
    rows: dict[str, list[float]] = {k: [] for k in ("R", "q", "diff", "err", "err_ind", "T")}
    base = res["correlated"][0.0]
    for R in g.SPHERES[1:]:
        r = res["correlated"][R]
        for j in range(len(KEEP)):
            d = r["keep"][:, j] - base["keep"][:, j]
            for key, val in (("R", R), ("q", j), ("diff", d.mean()),
                             ("err", d.std(ddof=1) / np.sqrt(len(d))),
                             ("err_ind", np.hypot(r["err"][KEEP[j]], base["err"][KEEP[j]])),
                             ("T", r["T"] + base["T"])):
                rows[key].append(float(val))
    return {k: np.array(v) for k, v in rows.items()}


def summary(res, analog):
    L = ["Task 2: efficiency of the variance-reduction techniques (per source neutron).",
         "FOM = 1/(rel^2 T); analog and implicit runs made here with the same N in the same session; gain = FOM ratio.",
         "z = (implicit - analog production run)/sqrt(err^2 + err_prod^2), |z| < 3 expected (unbiasedness).", ""]

    # A. implicit capture vs analog, single quantities
    L.append("A. Implicit capture + Russian roulette vs analog")
    L.append(f"  {'R':>4} {'quantity':28} {'analog':>22} {'FOM':>9} {'implicit':>22} {'FOM':>9} {'gain':>6} {'z':>6}")
    for R in g.SPHERES:
        a, v, P = res["analog"][R], res["implicit"][R], analog[R]
        qa, qv = task_quantities(a["mean"], a["err"]), task_quantities(v["mean"], v["err"])
        qp = task_quantities(P["mean"], P["err"])
        for (name, ma, ea), (_, mv, ev), (_, mp, ep) in zip(qa, qv, qp):
            fa, fv = fom(ma, ea, a["T"]), fom(mv, ev, v["T"])
            gain = fv / fa if fa > 0 else np.inf
            z = (mv - mp) / np.hypot(ev, ep) if np.hypot(ev, ep) > 0 else 0.0
            L.append(f"  {R:4.1f} {name:28} {ma:10.3e} +-{100 * rel(ma, ea):6.1f}% {fa:9.3g} "
                     f"{mv:10.3e} +-{100 * rel(mv, ev):6.1f}% {fv:9.3g} {gain:6.2f} {z:6.2f}")
        L.append("")

    # B. correlated differences, sphere - no sphere
    L.append("B. Correlated sampling: difference X(R) - X(no sphere), history by history")
    L.append("   err_ind = error if the two runs were independent = sqrt(err_R^2 + err_0^2); gain = (err_ind/err_corr)^2")
    L.append(f"  {'R':>4} {'quantity':18} {'difference':>22} {'err_ind':>9} {'gain':>6} {'FOM':>9} {'z vs analog':>11}")
    base = res["correlated"][0.0]
    for R in g.SPHERES[1:]:
        r = res["correlated"][R]
        for j, name in enumerate(KEEP_NAMES):
            d = r["keep"][:, j] - base["keep"][:, j]
            dm, de = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
            e_ind = np.hypot(r["err"][KEEP[j]], base["err"][KEEP[j]])
            gain = (e_ind / de) ** 2 if de > 0 else np.inf
            am, ae = analog[R]["mean"][KEEP[j]] - analog[0.0]["mean"][KEEP[j]], \
                np.hypot(analog[R]["err"][KEEP[j]], analog[0.0]["err"][KEEP[j]])
            z = (dm - am) / np.hypot(de, ae)
            L.append(f"  {R:4.1f} {name:18} {dm:10.3e} +-{100 * rel(dm, de):6.1f}% "
                     f"{e_ind:9.2e} {gain:6.2f} {fom(dm, de, r['T'] + base['T']):9.3g} {z:11.2f}")
    L.append("")

    L.append("Histories killed by Russian roulette (fraction), and time per configuration [s]:")
    for mode in res:
        L.append(f"  {mode:10} " + "  ".join(f"R={R:g}: {res[mode][R]['fates'][2] / res[mode][R]['N']:.3f}, "
                                              f"{res[mode][R]['T']:.0f} s" for R in g.SPHERES))
    return "\n".join(L)


if __name__ == "__main__":
    main()
