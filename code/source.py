"""
Source: Am-Be, chi(E) = 0.00398 sinh(5.1 sqrt(E)) exp(-E/0.7)  (E in MeV)  (A5, A15).
  sample_source(E_tab, F_tab) -> (x, y, u, v, w, E):  position S, 3D isotropic direction, energy [eV]
Energy: inversion of the tabulated CDF F(E) [MC Ch1 p.6-8], E in [0, 20 MeV], renormalised (A15).
Direction: mu = 2 xi1 - 1, phi = 2 pi xi2 [MC Ch1 p.7]; u, v in-plane, w along z.
Random numbers: numba's generator (seed with seed(s)).
Run:  python source.py   (validation: mean energy, isotropy, 25/25/50 split from S -> results/source_spectrum.png)
"""
import numpy as np
from numba import njit

XS, YS = 0.0, 45.0          # source position S [cm]
E_MAX_MEV = 20.0            # cut of the spectrum = top of the cross-section tables (A15)


def chi(E):
    """Am-Be spectrum [1/MeV per source neutron], E in MeV (assignment, source2)."""
    return 0.00398 * np.sinh(5.1 * np.sqrt(E)) * np.exp(-E / 0.7)


def cdf_table(n=200_001):
    """Energy grid [eV] and normalised CDF F(E) (trapezoidal rule on a fine grid)."""
    E = np.linspace(0.0, E_MAX_MEV, n)
    p = chi(E)
    F = np.concatenate(([0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(E))))
    return E * 1e6, F / F[-1]


@njit(cache=True)
def seed(s):
    np.random.seed(s)


@njit(cache=True)
def sample_energy(E_tab, F_tab):
    """E = F^-1(xi), linear between table points (F is piecewise linear)."""
    xi = np.random.random()
    k = np.searchsorted(F_tab, xi) - 1
    k = min(max(k, 0), len(F_tab) - 2)
    return E_tab[k] + (xi - F_tab[k]) / (F_tab[k + 1] - F_tab[k]) * (E_tab[k + 1] - E_tab[k])


@njit(cache=True)
def sample_direction():
    mu = 2.0 * np.random.random() - 1.0
    phi = 2.0 * np.pi * np.random.random()
    s = np.sqrt(1.0 - mu * mu)
    return s * np.cos(phi), s * np.sin(phi), mu


@njit(cache=True)
def sample_source(E_tab, F_tab):
    u, v, w = sample_direction()
    return XS, YS, u, v, w, sample_energy(E_tab, F_tab)


# ------------------------------- validation --------------------------------------------------
@njit(cache=True)
def _sample_many(n, E_tab, F_tab):
    out = np.empty((n, 6))
    for i in range(n):
        out[i] = sample_source(E_tab, F_tab)
    return out


def _check(name, mean, err, exact):
    ok = abs(mean - exact) < 4 * err
    print(f"  {name:28s}: {mean:.5f} +- {err:.5f}   exact {exact:.5f}  {'OK' if ok else 'FAIL'}")
    return ok


def validate(n=1_000_000, show=False):
    from scipy.integrate import quad
    import geometry as g
    E_tab, F_tab = cdf_table()
    seed(12345)
    S = _sample_many(n, E_tab, F_tab)
    E, u, v, w = S[:, 5] / 1e6, S[:, 2], S[:, 3], S[:, 4]      # E in MeV
    norm = quad(chi, 0, E_MAX_MEV, limit=200)[0]
    E_mean = quad(lambda e: e * chi(e), 0, E_MAX_MEV, limit=200)[0] / norm
    sq = np.sqrt(n)
    ok = _check("mean energy [MeV]", E.mean(), E.std() / sq, E_mean)
    ok &= _check("E[mu]", w.mean(), w.std() / sq, 0.0)
    ok &= _check("E[mu^2]", (w ** 2).mean(), (w ** 2).std() / sq, 1 / 3)
    ok &= _check("|u,v,w| = 1 (max deviation)", np.abs(u * u + v * v + w * w - 1).max(), 1e-12, 0.0)

    # region entered when leaving the recess from S: out (opening y = 50), cavity, or Cd (recess side walls).
    # Fly surface to surface, as the transport will: some lines (e.g. y = 40.1) are not boundaries inside the recess.
    m = 200_000
    up = cav = 0
    for i in range(m):
        x, y, reg = XS, YS, g.RECESS
        while reg == g.RECESS:
            d = g.distance(x, y, u[i], v[i], 0.0, g.R_T) + 1e-9      # small step past the surface
            x, y = x + d * u[i], y + d * v[i]
            reg = g.region(x, y, 0.0, g.R_T)
        up += reg == g.OUT
        cav += reg == g.CAVITY
    for name, k, exact in (("fraction up (escape)", up, 0.25), ("fraction into cavity", cav, 0.25),
                           ("fraction on recess walls", m - up - cav, 0.5)):
        p = k / m
        ok &= _check(name, p, np.sqrt(p * (1 - p) / m), exact)

    import matplotlib.pyplot as plt
    from pathlib import Path
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(E, bins=200, range=(0, 14), density=True, color="#9ecae1", label=f"sampled ({n:.0e} neutrons)")
    x = np.linspace(1e-4, 14, 1000)
    ax.plot(x, chi(x) / norm, "k", lw=1.2, label=r"$\chi(E)$ normalised on [0, 20] MeV")
    ax.set_xlabel("E [MeV]")
    ax.set_ylabel("pdf [1/MeV]")
    ax.legend()
    fig.tight_layout()
    path = Path(__file__).resolve().parent.parent / "results" / "source_spectrum.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=130)
    print("spectrum written to", path)
    if show:
        plt.show()
    return ok


if __name__ == "__main__":
    import sys
    raise SystemExit(0 if validate(show="--show" in sys.argv) else 1)
