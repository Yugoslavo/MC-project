
import numpy as np
from numba import njit

import geometry as g
import materials as m
from prepare_xs import OUT as XS_FILE

EFF = np.array([0.9, 0.1, 0.001])          # counting efficiency of D per band (assignment item 7)
E_TH, E_EPI = 0.125, 10.0                  # band limits [eV]
X0_FE, DX, NBIN = 45.0, 0.5, 20            # iron depth bins: x from 45 (BPE/Fe face) to 55 (outer face)
REACTIONS = ["Fe54(n,g)", "Fe58(n,g)", "Fe54(n,p)", "Fe56(n,p)", "Fe(n,g) total"]   # A11
NR = len(REACTIONS)
NSPEC = 124                                # 1e-5 eV ... 10^7.4 eV, 10 bins per decade

CAP_TL, CAP_COL, DET, DET_B, FE_CAPC = 0, 1, 2, 3, 6     # DET_B, DET_B+1, DET_B+2: entries per band
FE0 = 7
SPEC0 = FE0 + NR * NBIN
FE_TOT = SPEC0 + NSPEC                     # totals over the 10 cm of iron, one per reaction
NT = FE_TOT + NR                           # length of t
SPEC_EDGES = 10.0 ** (-5.0 + np.arange(NSPEC + 1) / 10.0)


# ------------------------------- data ---------------------------------------------------------
def load_activation():
    """Macroscopic cross sections of the 5 reactions of A11 on the iron union grid: (grid, table (5 x points))."""
    fe = m.load()["Fe"]
    xs = np.load(XS_FILE)
    names = [str(n) for n in fe["nuclides"]]
    S, E = fe["Sigma_nuc"], fe["E"]
    N = dict(zip(names, fe["N"]))
    i54, i58 = names.index("Fe54"), names.index("Fe58")
    act = np.array([S[i54, 2],                                               # Fe54 (n,g) -> Fe-55
                    S[i58, 2],                                               # Fe58 (n,g) -> Fe-59
                    N["Fe54"] * np.interp(E, xs["Fe54_E"], xs["Fe54_np"]),   # Fe54 (n,p) -> Mn-54
                    N["Fe56"] * np.interp(E, xs["Fe56_E"], xs["Fe56_np"]),   # Fe56 (n,p) -> Mn-56
                    S[:, 2].sum(axis=0)])                                    # all Fe (n,g)
    return np.ascontiguousarray(E), np.ascontiguousarray(act)


# ------------------------------- scoring (called by transport.history) -------------------------
@njit(cache=True)
def interp_rows(E, grid, tab):
    """Every row of tab at energy E (linear). Below grid[0]: 1/v, as for absorption in transport.xs_at."""
    if E < grid[0]:
        return tab[:, 0] * np.sqrt(grid[0] / max(E, 1e-12))
    k = min(np.searchsorted(grid, E, side="right") - 1, len(grid) - 2)
    f = min((E - grid[k]) / (grid[k + 1] - grid[k]), 1.0)
    return tab[:, k] + f * (tab[:, k + 1] - tab[:, k])


@njit(cache=True)
def band(E):
    if E < E_TH:
        return 0
    if E < E_EPI:
        return 1
    return 2


@njit(cache=True)
def score_detector(t, E, W):
    """Neutron entering D: counted with probability eps(E); the expected value W eps(E) is scored."""
    b = band(E)
    t[DET] += W * EFF[b]
    t[DET_B + b] += W


@njit(cache=True)
def score_hollow(t, x, y, u, v, d, E, W):
    """Vacuum flight of length d from (x, y). The circle rho = R_IN is always a surface of geometry.distance(),
    so the whole flight is inside or outside the hollow: test its midpoint."""
    xm, ym = x + 0.5 * d * u, y + 0.5 * d * v
    if xm * xm + ym * ym < g.R_IN * g.R_IN:
        k = min(max(int(10.0 * (np.log10(max(E, 1e-12)) + 5.0)), 0), NSPEC - 1)
        t[SPEC0 + k] += W * d


@njit(cache=True)
def _add_iron(t, b, sig, wl):
    for r in range(NR):
        t[FE0 + r * NBIN + b] += wl * sig[r]
        t[FE_TOT + r] += wl * sig[r]


@njit(cache=True)
def score_iron(t, x, u, L, E, act_E, act, W):
    """Flight of length L in the iron, from x along u: split over the depth bins, track length W Sigma_r l."""
    sig = interp_rows(E, act_E, act)
    x1 = x + L * u
    lo, hi = min(x, x1), max(x, x1)
    if hi - lo < 1e-12:                    # flight (almost) parallel to the face: one bin
        _add_iron(t, min(max(int((x - X0_FE) / DX), 0), NBIN - 1), sig, W * L)
        return
    b0 = min(max(int((lo - X0_FE) / DX), 0), NBIN - 1)
    b1 = min(max(int((hi - X0_FE) / DX), 0), NBIN - 1)
    for b in range(b0, b1 + 1):
        a = lo if b == 0 else max(lo, X0_FE + b * DX)            # outer bins open: nothing lost to rounding
        c = hi if b == NBIN - 1 else min(hi, X0_FE + (b + 1) * DX)
        if c > a:
            _add_iron(t, b, sig, W * L * (c - a) / (hi - lo))     # path length in the bin = L * (share of |dx|)


@njit(cache=True)
def score_flight(t, reg, x, u, L, E, S, W, act_E, act):
    """Flight of length L through a material region (S = Sigma_nuc at E, nuclides x 5)."""
    if reg == g.TARGET:
        t[CAP_TL] += W * S[:, 2].sum() * L       #Expected number of captures in the flight
    elif reg == g.FE:
        score_iron(t, x, u, L, E, act_E, act, W)


@njit(cache=True)
def score_collision(t, reg, rx, W):
    if rx == 2:              # Absoption radiative
        if reg == g.TARGET:
            t[CAP_COL] += W
        elif reg == g.FE:
            t[FE_CAPC] += W


@njit(cache=True)
def score_collision_implicit(t, reg, S, St, W):
    """Implicit capture: no capture is sampled, so the collision estimator scores the expected one, W Sigma_g/Sigma_t."""
    if reg == g.TARGET:
        t[CAP_COL] += W * S[:, 2].sum() / St
    elif reg == g.FE:
        t[FE_CAPC] += W * S[:, 2].sum() / St


# ------------------------------- results -----------------------------------------------------
def iron_totals(mean, err):
    """(NR,) reactions per source neutron over the whole 10 cm of iron, and their standard errors (per history)."""
    return mean[FE_TOT:FE_TOT + NR], err[FE_TOT:FE_TOT + NR]


def iron_profile(mean, err):
    """(NR x NBIN) reactions per source neutron per cm of depth, and their standard errors."""
    sl = slice(FE0, FE0 + NR * NBIN)
    return mean[sl].reshape(NR, NBIN) / DX, err[sl].reshape(NR, NBIN) / DX


def spectrum(mean, err):
    """Flux per unit lethargy in the hollow [1/cm per source neutron per unit length]:
    phi = (sum W l) / (N * area * du), area = pi (R_IN^2 - r_T^2), du = ln(10)/10."""
    area = np.pi * (g.R_IN ** 2 - g.R_T ** 2)
    du = np.log(10.0) / 10.0
    sl = slice(SPEC0, SPEC0 + NSPEC)
    return mean[sl] / (area * du), err[sl] / (area * du)


# ------------------------------- validation ---------------------------------------------------
# transport imports tallies (for the scoring functions above); imported here, after them, so that the circular
# import is safe whichever module is loaded first.
import transport as tr  # noqa: E402


def _check(name, mean, err, exact):
    ok = abs(mean - exact) <= 4 * err + 1e-12
    print(f"  {name:46s}: {mean:.5g} +- {err:.2g}   exact {exact:.5g}  {'OK' if ok else 'FAIL'}")
    return ok


def validate():
    import time
    import source as s
    E_tab, F_tab = s.cdf_table()
    MATS, REG_MAT, LEV, ACT_E, ACT = tr.load_tables()
    s.seed(2027)
    ok = True

    # 1. all vacuum: entries into D = in-plane angle of D seen from S, arcsin(1/75)/pi (S-D distance 75 cm,
    #    D fully visible); track in the hollow = int dA/(4 rho) over r_T < r < R_IN (transport.py check)
    n = 1_000_000
    T1, T2, _, _, _ = tr.run(n, 15.0, g.R_T, E_tab, F_tab, MATS, -np.ones(len(g.NAMES), dtype=np.int64), LEV,
                             ACT_E, ACT)
    mean, err = tr.stats(T1, T2, n)
    ent, ent_e = mean[DET_B:DET_B + 3].sum(), np.sqrt((err[DET_B:DET_B + 3] ** 2).sum())
    ok &= _check("vacuum: entries into D per source neutron", ent, ent_e, np.arcsin(1 / 75) / np.pi)
    ok &= _check("vacuum: counts = 0.001 x entries (all fast)", mean[DET], err[DET], 0.001 * ent)
    hol = mean[SPEC0:SPEC0 + NSPEC].sum()
    hol_e = np.sqrt((err[SPEC0:SPEC0 + NSPEC] ** 2).sum())
    ok &= _check("vacuum: track in the hollow [cm]", hol, hol_e, tr._ring_integral(g.R_T, g.R_IN))

    # 2. real materials, R = 15: track length and collision estimators of the same captures must agree (paired)
    n = 300_000
    t0 = time.time()
    D1, D2 = _paired(n, 15.0, g.R_T, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT)
    md, ed = tr.stats(D1, D2, n)
    print(f"  (paired run, R = 15: {n:.0e} histories in {time.time() - t0:.1f} s)")
    ok &= _check("Au capture: track length - collision", md[0], ed[0], 0.0)
    ok &= _check("Fe (n,g): sum of the depth bins - collisions", md[1], ed[1], 0.0)

    # 3. the per-history totals over the 10 cm equal the sum of the 20 bins (same scores, rounding only)
    T1 = tr.run(20_000, 15.0, g.R_T, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT)[0]
    bins = T1[FE0:FE0 + NR * NBIN].reshape(NR, NBIN).sum(axis=1)
    dev = float(np.max(np.abs(T1[FE_TOT:FE_TOT + NR] - bins) / bins))
    ok &= _check("Fe totals vs sum of bins (max rel. difference)", dev, 1e-12, 0.0)
    return ok


@njit(cache=True)
def _paired(n, R_sph, r_T, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT):
    """Per-history differences track length - collision (Au capture; Fe (n,g)): sums and sums of squares."""
    D1, D2 = np.zeros(2), np.zeros(2)
    h = np.zeros((tr.NREG, tr.NQ))
    t = np.zeros(NT)
    tot = FE0 + (NR - 1) * NBIN                     # first bin of "Fe(n,g) total"
    for _ in range(n):
        h[:, :] = 0.0
        t[:] = 0.0
        tr.history(R_sph, r_T, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT, h, t)
        a = t[CAP_TL] - t[CAP_COL]
        b = t[tot:tot + NBIN].sum() - t[FE_CAPC]
        D1[0] += a
        D1[1] += b
        D2[0] += a * a
        D2[1] += b * b
    return D1, D2


def preview(n=1_000_000):
    """Short analog run of the 5 configurations: the task quantities with their errors and FOM (not the final runs)."""
    import time
    import source as s
    E_tab, F_tab = s.cdf_table()
    MATS, REG_MAT, LEV, ACT_E, ACT = tr.load_tables()
    s.seed(1)
    tr.run(1000, 0.0, g.R_T, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT)       # compile outside the timing
    print(f"\n  preview, analog, {n:.0e} histories per configuration (per source neutron; FOM = 1/(rel^2 T))")
    print(f"  {'R [cm]':>6s} {'Au capture':>22s} {'FOM':>8s} {'counts at D':>22s} {'FOM':>8s} {'Fe (n,g) total':>12s} {'T [s]':>6s}")
    for R in g.SPHERES:
        t0 = time.time()
        T1, T2, _, _, _ = tr.run(n, R, g.R_T, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT)
        T = time.time() - t0
        mean, err = tr.stats(T1, T2, n)
        prof, _ = iron_profile(mean, err)
        cells = []
        for i in (CAP_TL, DET):
            rel = err[i] / mean[i] if mean[i] > 0 else np.inf
            cells.append(f"{mean[i]:.3e} +-{100 * rel:5.1f}%")
            cells.append(f"{1 / (rel * rel * T):8.2g}" if np.isfinite(rel) else f"{'-':>8s}")
        print(f"  {R:6.1f} {cells[0]:>22s} {cells[1]} {cells[2]:>22s} {cells[3]} {prof[-1].sum() * DX:12.3e} {T:6.1f}")


if __name__ == "__main__":
    good = validate()
    preview()
    raise SystemExit(0 if good else 1)
