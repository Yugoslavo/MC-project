"""
Spectrum diagnostic "without the sample": spectrum in the hollow with the Au target replaced by vacuum (r_T = 0), for the
5 configurations, compared with the production spectrum of run_analog.py (target in place).
Same N, batches and seeds as run_analog.py (configuration k, batch b: seed SEED0 + 1000 k + b), so every history is
identical to its production twin until it first reaches the target position: the two spectra are positively
correlated, and the independent-run error used for the ratio is conservative.
Without the target the scoring zone is the full disc r < R_IN (area pi R_IN^2) instead of the ring R_T < r < R_IN.
Output: results/npz/spectrum_noT_R<R>.npz, results/spectrum_notarget_summary.txt, results/figures/fig3b_spectrum_notarget.*
Run:  python run_spectrum.py run <k> [N]   (configuration k = 0..4, default N = 1e7; one process per configuration)
      python run_spectrum.py report        (summary + figure, once the 5 runs exist)
"""
import sys
import time

import numpy as np

import geometry as g
import run_analog as ra
import source as s
import tallies as tl
import transport as tr

AREA_NOT = np.pi * g.R_IN ** 2                       # scoring zone without the target
AREA_T = np.pi * (g.R_IN ** 2 - g.R_T ** 2)          # with the target (tallies.spectrum)
DU = np.log(10.0) / 10.0
BANDS = [("E < 0.125 eV (thermal)", 1e-5, 0.125), ("0.125-10 eV (epithermal)", 0.125, 10.0),
         ("bin around 4.9 eV (Au resonance)", 10 ** 0.6, 10 ** 0.7), ("> 10 eV (fast)", 10.0, 1e8)]


def npz_path(R):
    return ra.NPZ / f"spectrum_noT_R{R:g}.npz"


def run(k, n):
    """Configuration k without the target, NB batches with the seeds of run_analog.py."""
    R = g.SPHERES[k]
    MATS, REG_MAT, LEV, ACT_E, ACT = tr.load_tables()
    E_tab, F_tab = s.cdf_table()
    tr.run(100, R, 0.0, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT)       # compile outside the timing
    nb = n // ra.NB
    T1, T2 = np.zeros(tl.NT), np.zeros(tl.NT)
    t0 = time.time()
    for b in range(ra.NB):
        s.seed(ra.SEED0 + 1000 * k + b)
        a1, a2, _, _, _ = tr.run(nb, R, 0.0, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT)
        T1 += a1
        T2 += a2
    N = nb * ra.NB
    mean, err = tr.stats(T1, T2, N)
    np.savez(npz_path(R), R=R, N=N, T=time.time() - t0, mean=mean, err=err)
    print(f"R = {R:g}: {N:.1e} histories without target in {time.time() - t0:.0f} s, written {npz_path(R)}")


def spec(d, area):
    """E phi(E) per bin and its error (as tallies.spectrum, with the given scoring area)."""
    sl = slice(tl.SPEC0, tl.SPEC0 + tl.NSPEC)
    return d["mean"][sl] / (area * DU), d["err"][sl] / (area * DU)


def band_flux(phi, err, lo, hi):
    """Flux integrated over the bins inside [lo, hi): sum of E phi du; error: bins of one run added in quadrature
    (neighbouring bins are positively correlated, so this slightly underestimates it)."""
    e = tl.SPEC_EDGES
    sel = (e[:-1] >= lo * 0.999) & (e[1:] <= hi * 1.001)
    return (phi[sel] * DU).sum(), np.sqrt(((err[sel] * DU) ** 2).sum())


def report():
    import matplotlib.pyplot as plt
    import plots as pl
    L = ["Spectrum diagnostic: spectrum in the hollow WITHOUT the sample (Au target replaced by vacuum) vs WITH it (production run).",
         "Integrated flux per band [cm^-1 per source neutron, per unit length in z]; ratio = with target / without.",
         "Same seeds as the production runs (correlated): the ratio error (independent formula) is conservative.", ""]
    L.append(f"{'R [cm]':>6} {'N':>8} | " + " | ".join(f"{b[0]:>34}" for b in BANDS))
    res = {}
    for R in g.SPHERES:
        dn = np.load(npz_path(R))
        dt = np.load(ra.NPZ / f"analog_R{R:g}.npz")
        pn, en = spec(dn, AREA_NOT)
        pt, et = spec(dt, AREA_T)
        res[R] = (pn, en, pt, et)
        row = f"{R:6.1f} {int(dn['N']):8.1e} |"
        for _, lo, hi in BANDS:
            fn, sn = band_flux(pn, en, lo, hi)
            ft, st = band_flux(pt, et, lo, hi)
            if fn > 0 and ft > 0:
                r = ft / fn
                rs = r * np.hypot(sn / fn, st / ft)
                row += f" {fn:9.3e} +-{100 * sn / fn:4.1f}%  ratio {r:5.3f}+-{rs:5.3f} |"
            else:
                row += f" {fn:9.3e} (empty with or without target)    |"
        L.append(row.rstrip(" |"))
    text = "\n".join(L)
    print(text)
    (ra.RESULTS / "spectrum_notarget_summary.txt").write_text(text + "\n", encoding="utf-8")

    edges = tl.SPEC_EDGES
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.3, 1]})
    top = 0.0
    for R in g.SPHERES:
        pn, en, pt, et = res[R]
        top = max(top, float(pn.max()))
        pos = pn > 0
        a1.stairs(np.where(pos, pn, np.nan), edges, color=pl.CONF_COLOR[R], ls=pl.CONF_STYLE[R], lw=1.4,
                  label=pl.conf_label(R))
        a1.fill_between(edges[:-1], np.where(pos, np.maximum(pn - en, pn * 1e-3), np.nan),
                        np.where(pos, pn + en, np.nan), step="post", color=pl.CONF_COLOR[R], alpha=0.18, lw=0)
        both = (pn > 0) & (pt > 0) & (en < 0.3 * pn)         # ratio only where the no-target bin is meaningful
        r = np.where(both, pt / np.where(pn > 0, pn, 1.0), np.nan)
        a2.stairs(r, edges, color=pl.CONF_COLOR[R], ls=pl.CONF_STYLE[R], lw=1.2, label=pl.conf_label(R),
                  baseline=None)                                # no vertical line down to 0 at the ends
    for ax in (a1, a2):
        for E in (0.125, 4.9, 10.0):
            ax.axvline(E, color=pl.INK2, lw=0.7, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 2e7)
        ax.set_xlabel("neutron energy E [eV]")
    a1.set_yscale("log")
    a1.set_ylim(top * 1e-4, top * 3)
    a1.set_ylabel(r"$E\,\phi(E)$ [cm$^{-1}$ per source neutron]")
    a1.set_title(f"(a) without the sample (r < {g.R_IN:g} cm, target = vacuum)", fontsize=9)
    a1.legend(fontsize=7, loc="upper center", ncol=2)
    a2.axhline(1.0, color=pl.INK2, lw=0.8)
    a2.set_ylim(0.85, 1.1)
    a2.set_ylabel("with target / without target")
    a2.set_title("(b) flux depression caused by the Au target (bins with rel. err < 30 %)", fontsize=9)
    fig.suptitle(f"Spectrum diagnostic: spectrum at the target position without the sample, N = {int(dn['N']):.0e} per configuration",
                 fontsize=10)
    pl.save(fig, "fig3b_spectrum_notarget")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(float(sys.argv[3])) if len(sys.argv) > 3 else 10_000_000)
    else:
        report()
