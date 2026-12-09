"""
Production runs of the analog game (no variance reduction): tasks 1a, 1b, 1c and the spectrum diagnostic, for the
5 configurations (no sphere + the 4 cylinders of set2). These results are
  - the answers to the tasks (each reaches the 15 % target without variance reduction, review 2026-11-30 §3),
  - the unbiased reference that the variance-reduction runs (run_vr.py) must reproduce,
  - the analog FOM = 1 / (rel^2 T) of task 2  [MC Ch1 p.15, Ch4 p.24].
Each configuration is run in NB batches of N/NB histories. The error is the usual s/sqrt(N) over histories
[MC Ch1 p.9-13]; the spread of the batch means gives a second, independent error estimate: if the two disagree,
the history error is not reliable yet (heavy-tailed scores, e.g. the counts at D).
Output: results/npz/analog_R<R>.npz (one per configuration) and results/analog_summary.txt.
Run:  python run_analog.py [N]      (N histories per configuration, default 1e7; e.g. python run_analog.py 1e5)
"""
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

import geometry as g
import source as s
import tallies as tl
import transport as tr

RESULTS = Path(__file__).resolve().parent.parent / "results"
NPZ = RESULTS / "npz"                         # raw result arrays (not human-readable)
NB = 10                       # batches per configuration
SEED0 = 20261201              # configuration k uses seeds SEED0 + 1000 k + batch (independent runs)


def run_config(R, n, k, tables, E_tab, F_tab):
    """n histories of configuration R in NB batches. Returns a dict of results (sums, means, errors, batches)."""
    MATS, REG_MAT, LEV, ACT_E, ACT = tables
    nb = n // NB
    T1, T2 = np.zeros(tl.NT), np.zeros(tl.NT)
    S1, S2 = np.zeros((tr.NREG, tr.NQ)), np.zeros((tr.NREG, tr.NQ))
    fates = np.zeros(3)                                 # absorbed, leaked, killed (roulette; 0 here)
    batch = np.zeros((NB, tl.NT))                       # batch means of the tallies
    t0 = time.time()
    for b in range(NB):
        s.seed(SEED0 + 1000 * k + b)
        a1, a2, b1, b2, f = tr.run(nb, R, g.R_T, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT)
        T1 += a1
        T2 += a2
        S1 += b1
        S2 += b2
        fates += f
        batch[b] = a1 / nb
    T = time.time() - t0
    N = nb * NB
    mean, err = tr.stats(T1, T2, N)
    return {"R": R, "N": N, "T": T, "T1": T1, "T2": T2, "S1": S1, "S2": S2, "fates": fates,
            "mean": mean, "err": err, "batch": batch,
            "err_batch": batch.std(axis=0, ddof=1) / np.sqrt(NB)}      # error of the mean from the batch spread


def rel(m, e):
    return e / m if m > 0 else np.inf


def fom(m, e, T):
    r = rel(m, e)
    return 1.0 / (r * r * T) if 0 < r < np.inf else 0.0


def summary(res):
    """Text table of the task quantities (per source neutron)."""
    L = ["Analog runs (no variance reduction). Per source neutron (and per unit length in z, A1).",
         "err = s/sqrt(N) over histories; batch = error from the spread of the 10 batch means; FOM = 1/(rel^2 T).", ""]
    L.append(f"{'R [cm]':>6} {'N':>9} {'T [s]':>7} {'hist/s':>8} | {'Au capture (1a)':>22} {'batch':>6} {'FOM':>7} |"
             f" {'counts at D (1b)':>22} {'batch':>6} {'FOM':>7}")
    for r in res:
        m, e, eb, T = r["mean"], r["err"], r["err_batch"], r["T"]
        row = f"{r['R']:6.1f} {r['N']:9.2e} {T:7.1f} {r['N'] / T:8.0f} |"
        for i in (tl.CAP_TL, tl.DET):
            row += (f" {m[i]:10.4e} +- {100 * rel(m[i], e[i]):5.1f}% {100 * rel(m[i], eb[i]):5.1f}%"
                    f" {fom(m[i], e[i], T):7.3g} |")
        L.append(row.rstrip(" |"))
    L += ["", "Counts at D by band (entries per source neutron, x efficiency = contribution to the counts):"]
    for r in res:
        m, e = r["mean"], r["err"]
        parts = []
        for b, name in enumerate(("E<0.125 eV", "0.125-10 eV", ">10 eV")):
            i = tl.DET_B + b
            parts.append(f"{name}: {m[i]:.3e} +- {100 * rel(m[i], e[i]):.0f}% (counts {tl.EFF[b] * m[i]:.2e})")
        L.append(f"  R = {r['R']:4.1f}  " + "; ".join(parts))
    L += ["", "Iron activation (1c), total over the 10 cm (reactions per source neutron), and the deepest bin:"]
    for r in res:
        prof, perr = tl.iron_profile(r["mean"], r["err"])
        tots, tots_e = tl.iron_totals(r["mean"], r["err"])
        parts = []
        for j, name in enumerate(tl.REACTIONS):
            tot, tot_e = tots[j], tots_e[j]
            parts.append(f"{name} {tot:.3e} +- {100 * rel(tot, tot_e):.1f}% (last bin +- {100 * rel(prof[j, -1], perr[j, -1]):.0f}%)")
        L.append(f"  R = {r['R']:4.1f}  " + "; ".join(parts))
    L += ["", "Generic: fraction absorbed / leaked, collisions per history:"]
    for r in res:
        n = r["N"]
        L.append(f"  R = {r['R']:4.1f}  absorbed {r['fates'][0] / n:.4f}, leaked {r['fates'][1] / n:.4f}, "
                 f"{r['S1'][:, tr.COLL].sum() / n:.2f} collisions per history")
    return "\n".join(L)


def main():
    n = int(float(sys.argv[1])) if len(sys.argv) > 1 else 10_000_000
    NPZ.mkdir(parents=True, exist_ok=True)
    E_tab, F_tab = s.cdf_table()
    tables = tr.load_tables()
    MATS, REG_MAT, LEV, ACT_E, ACT = tables
    tr.run(100, 0.0, g.R_T, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT)     # compile outside the timing
    res = []
    for k, R in enumerate(g.SPHERES):
        r = run_config(R, n, k, tables, E_tab, F_tab)
        arrays: dict[str, Any] = {key: np.asarray(val) for key, val in r.items()}   # Any: Pylance would
        np.savez(NPZ / f"analog_R{R:g}.npz", **arrays)    # otherwise match the values to savez's allow_pickle
        print(f"R = {R:4.1f}: {r['N']:.2e} histories in {r['T']:.0f} s", flush=True)
        res.append(r)
    text = summary(res)
    print("\n" + text)
    (RESULTS / "analog_summary.txt").write_text(text + "\n", encoding="utf-8")
    print("\nwritten", RESULTS / "analog_summary.txt")


if __name__ == "__main__":
    main()
