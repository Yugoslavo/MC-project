"""
Transport of neutron histories (MC Ch4 p.13-16), analog or with the two
variance-reduction techniques, each behind a switch:
  implicit=True    implicit capture (survival biasing) [MC Ch4 p.45]: no absorption is sampled; at each collision the
                   expected absorption W Sa/St is scored and W <- W Ss/St; then Russian roulette [MC Ch4 p.18]:
                   if W < W0, the neutron survives with probability W0 and weight W/W0, otherwise it is killed.
  correlated=True  correlated sampling [MC Ch2 p.12-14]: history i starts from seed seed0 + i, so it uses the same
                   random numbers in every configuration (differences between configurations get a smaller variance).
  load_tables()            -> MATS, REG_MAT, LEV, ACT_E, ACT  (cross sections for numba, region -> material,
                              inelastic levels, iron activation table of tallies.py)
  history(R_sph, r_T, ...) -> fate (ABSORBED, LEAKED, KILLED); adds the scores of this history to h[region, quantity]
                              (generic) and to t (task tallies, tallies.py)
  run(n, R_sph, r_T, ...)  -> sums of the task tallies and of their squares over n histories, the same for the
                              generic scores, fate counts
  stats(S1, S2, n)         -> mean per source neutron and its standard error s/sqrt(n) [MC Ch1 p.9-13]
Walk across regions [MC Ch4 p.15, "general case"]: one optical length tau = -ln xi is spent region by region;
in vacuum the neutron goes straight to the next surface. After a surface the point is pushed EPS further, so that
geometry.region() finds the region on the other side.
Statistical weight W: 1 in the analog game, lowered by implicit capture; every score (generic and task) is W-weighted.
Scores per region (generic; the task tallies are in tallies.py):
  TRACK  track length l [cm]                  track-length estimator of the integrated flux [MC Ch4 p.19-20]
  RT     Sigma_t * l                          } same mean as COLL: the number of collisions
  COLL   number of collisions                 }
  RA     Sigma_a * l (a = capture+charged+other) } same mean as ABS: the number of absorptions
  ABS    number of absorptions                }
Below the first table point (1e-5 eV): absorption ~ 1/v, scattering constant.
Run:  python transport.py   (validation)
"""
import time

import numpy as np
from numba import njit
from numba.typed.typedlist import List

import geometry as g
import materials as m
import physics as p
import source as s
import tallies as tl

EPS = 1e-9                                   # push past a surface [cm]
ABSORBED, LEAKED, KILLED = 0, 1, 2          # history fates (KILLED: by Russian roulette)
W0 = 0.1                                     # roulette threshold (course convention)
TRACK, RT, COLL, RA, ABS = range(5)
QNAMES = ["track", "Sigma_t*l", "collisions", "Sigma_a*l", "absorptions"]
NREG, NQ = len(g.NAMES), len(QNAMES)


# ------------------------------- data ---------------------------------------------------------
def load_tables():
    """MATS[k] = (energy grid, Sigma_nuc (nuclides x 5 x points), awr, global nuclide ids) for the k-th material of
    materials.MATERIALS; REG_MAT[region] = k, or -1 for vacuum (geometry.MATERIAL); LEV = inelastic levels;
    ACT_E, ACT = iron grid and the 5 activation cross sections (tallies.load_activation)."""
    mats = m.load()
    names = list(m.MATERIALS)
    MATS = List()
    for name in names:
        d = mats[name]
        MATS.append((np.ascontiguousarray(d["E"]), np.ascontiguousarray(d["Sigma_nuc"]),
                     np.ascontiguousarray(d["awr"]), p.global_ids(d["nuclides"])))
    REG_MAT = np.array([names.index(mat) if mat else -1 for mat in g.MATERIAL], dtype=np.int64)
    ACT_E, ACT = tl.load_activation()
    return MATS, REG_MAT, p.load_levels(), ACT_E, ACT


@njit(cache=True)
def xs_at(E, grid, Sn):
    """Sigma_nuc at energy E, shape (nuclides, 5): linear interpolation (exact for ENDF data). Below grid[0] = 1e-5 eV:
    capture, charged, other scaled by sqrt(grid[0]/E) (1/v), elastic and inelastic kept constant."""
    if E >= grid[0]:
        k = min(np.searchsorted(grid, E, side="right") - 1, len(grid) - 2)
        f = min((E - grid[k]) / (grid[k + 1] - grid[k]), 1.0)
        return Sn[:, :, k] + f * (Sn[:, :, k + 1] - Sn[:, :, k])
    S = Sn[:, :, 0].copy()
    S[:, 2:] *= np.sqrt(grid[0] / max(E, 1e-12))     # max(): guard against E = 0 (probability 2^-53)
    return S


# ------------------------------- one history --------------------------------------------------
@njit(cache=True)
def history(R_sph, r_T, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT, h, t, implicit=False):
    """One history (report: history flowchart). Adds its scores to h[region, quantity] and to t (tallies)."""

    W = 1.0                                               # statistical weight
    x, y, u, v, w, E = s.sample_source(E_tab, F_tab) # Birth of a history
    reg = g.region(x, y, R_sph, r_T)
    tau = p.sample_tau()         # Random                
    while True:
        if reg == g.OUT:                                  # crossed the red dashed line (A2)
            return LEAKED
        d = g.distance(x, y, u, v, R_sph, r_T)
        k = REG_MAT[reg]
        if k < 0:                                         # k < 0 : vacuum: no collision
            if d == np.inf:                               # flying exactly along z (probability 0)
                return LEAKED
            h[reg, TRACK] += W * d
            if reg == g.CAVITY:
                tl.score_hollow(t, x, y, u, v, d, E, W)   # spectrum at the target position 
            x, y = x + (d + EPS) * u, y + (d + EPS) * v
            new = g.region(x, y, R_sph, r_T)
            if new == g.DET and reg != g.DET:
                tl.score_detector(t, E, W)                # entry into D (task 1b)
            reg = new
            continue
        grid, Sn, awr, ids = MATS[k]  #En grid, cross sections, awr, id 
        S = xs_at(E, grid, Sn)        # Macroscopic cross sections at E, shape (nuclides, 5)
        St = S.sum()
        Sa = S[:, 2:].sum()
        if St * d > tau:                                  # the collision happens inside this region
            ds = tau / St  # distance flew before collision                                  
            h[reg, TRACK] += W * ds
            h[reg, RT] += W * St * ds     # expected nbr of collisions, Reaction rate Total
            h[reg, RA] += W * Sa * ds     # expected nbr of absorption 
            tl.score_flight(t, reg, x, u, ds, E, S, W, ACT_E, ACT)  
            # fill array t with scores of the AU and Fe tallies
            #Expected number of captures in the flight
            x, y = x + ds * u, y + ds * v
            h[reg, COLL] += W
            if implicit:          #implicit : Russian Roulette
                h[reg, ABS] += W * Sa / St                # expected absorption, scored instead of sampled
                tl.score_collision_implicit(t, reg, S, St, W)
                if St - Sa <= 0.0:                        # pure absorber at this energy: nothing survives
                    return ABSORBED
                W *= (St - Sa) / St
                _, rx, E, u, v, w = p.collide(E, u, v, w, S, awr, ids, LEV, True)   # scattering only
                if W < W0:                                # Russian roulette [MC Ch4 p.18]
                    if np.random.random() < W0:
                        W /= W0
                    else:
                        return KILLED
            else:                                         # analog
                _, rx, E, u, v, w = p.collide(E, u, v, w, S, awr, ids, LEV) # rx is a random reaction
                tl.score_collision(t, reg, rx, W)
                if rx >= 2:                               # capture, charged, other (A17)
                    h[reg, ABS] += W
                    return ABSORBED
            tau = p.sample_tau()                          # new flight from the collision point
        else:                                             # cross the region, spend Sigma_t d of the optical length
            h[reg, TRACK] += W * d
            h[reg, RT] += W * St * d
            h[reg, RA] += W * Sa * d
            tl.score_flight(t, reg, x, u, d, E, S, W, ACT_E, ACT)
            tau -= St * d
            x, y = x + (d + EPS) * u, y + (d + EPS) * v
            reg = g.region(x, y, R_sph, r_T)


@njit(cache=True)
def run(n, R_sph, r_T, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT, implicit=False, correlated=False, seed0=0):
    """n histories. Returns T1, T2 = sums of the per-history task tallies (tallies.py) and of their squares,
    S1, S2 = the same for the generic scores h[region, quantity], fates = [absorbed, leaked, killed].
    correlated=True: history i is seeded with seed0 + i (same random numbers in every configuration)."""
    T1, T2 = np.zeros(tl.NT), np.zeros(tl.NT)
    S1, S2 = np.zeros((NREG, NQ)), np.zeros((NREG, NQ))
    fates = np.zeros(3)
    h = np.zeros((NREG, NQ))
    t = np.zeros(tl.NT)
    for i in range(n):
        if correlated:
            np.random.seed(seed0 + i)
        h[:, :] = 0.0
        t[:] = 0.0
        fates[history(R_sph, r_T, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT, h, t, implicit)] += 1.0
        T1 += t
        T2 += t * t
        S1 += h
        S2 += h * h
    return T1, T2, S1, S2, fates


def stats(S1, S2, n):
    """Mean per source neutron and standard error of the mean, s/sqrt(n) [MC Ch1 p.9-13]."""
    mean = S1 / n
    var = np.maximum(S2 / n - mean ** 2, 0.0) * n / (n - 1)
    return mean, np.sqrt(var / n)


# ------------------------------- validation ---------------------------------------------------
def _check(name, mean, err, exact):
    ok = abs(mean - exact) <= 4 * err + 1e-12
    print(f"  {name:46s}: {mean:.5g} +- {err:.2g}   exact {exact:.5g}  {'OK' if ok else 'FAIL'}")
    return ok


@njit(cache=True)
def _paired(n, R_sph, r_T, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT, implicit=False):
    """Per region: sums of the per-history differences COLL - RT and ABS - RA, and of their squares."""
    D1, D2 = np.zeros((NREG, 2)), np.zeros((NREG, 2))
    h = np.zeros((NREG, NQ))
    t = np.zeros(tl.NT)
    for _ in range(n):
        h[:, :] = 0.0
        history(R_sph, r_T, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT, h, t, implicit)
        for r in range(NREG):
            a, b = h[r, COLL] - h[r, RT], h[r, ABS] - h[r, RA]
            D1[r, 0] += a
            D1[r, 1] += b
            D2[r, 0] += a * a
            D2[r, 1] += b * b
    return D1, D2


def _flux_integral(region_test, box):
    """Integral of dA / (4 rho) over a region, rho = distance to the source S. Uncollided flux of a line source in
    vacuum per unit length: phi = 1/(4 rho) (3D isotropic directions, A1)."""
    from scipy.integrate import dblquad
    x0, x1, y0, y1 = box
    f = lambda yy, xx: (1.0 / (4.0 * np.hypot(xx - s.XS, yy - s.YS))) if region_test(xx, yy) else 0.0
    return dblquad(f, x0, x1, y0, y1, epsabs=1e-7, epsrel=1e-6)[0]


def _ring_integral(r0, r1, cx=0.0, cy=0.0):
    """Integral of dA / (4 rho) over the ring r0 < r < r1 centred at (cx, cy) (polar coordinates, smooth integrand)."""
    from scipy.integrate import dblquad
    f = lambda phi, r: r / (4.0 * np.hypot(cx + r * np.cos(phi) - s.XS, cy + r * np.sin(phi) - s.YS))
    return dblquad(f, r0, r1, 0.0, 2 * np.pi, epsabs=1e-9, epsrel=1e-8)[0]


def validate():
    E_tab, F_tab = s.cdf_table()
    MATS, REG_MAT, LEV, ACT_E, ACT = load_tables()
    R, rT, ok = 15.0, g.R_T, True
    s.seed(2026)

    # 1. cross sections below the table: 1/v absorption, constant scattering, continuous at 1e-5 eV
    grid, Sn = MATS[0][0], MATS[0][1]                       # BPE
    S0, Sl = xs_at(grid[0], grid, Sn), xs_at(grid[0] / 100, grid, Sn)
    ok &= _check("BPE below 1e-5 eV: Sigma_a(E0/100)/Sigma_a(E0)", Sl[:, 2:].sum() / S0[:, 2:].sum(), 1e-12, 10.0)
    ok &= _check("BPE below 1e-5 eV: Sigma_s(E0/100)/Sigma_s(E0)", Sl[:, :2].sum() / S0[:, :2].sum(), 1e-12, 1.0)

    # 2. everything vacuum: the track length per history in a region equals the integral of the uncollided flux
    #    of the line source, int dA / (4 rho) (all points of these regions are seen from S without leaving)
    n = 2_000_000
    t0 = time.time()
    _, _, S1, S2, fates = run(n, R, rT, E_tab, F_tab, MATS, -np.ones(NREG, dtype=np.int64), LEV, ACT_E, ACT)
    mean, err = stats(S1, S2, n)
    print(f"  (vacuum run: {n:.0e} histories in {time.time() - t0:.1f} s)")
    ok &= _check("vacuum: fraction leaked", fates[1] / n, 1e-12, 1.0)
    ok &= _check("vacuum: track in detector D [cm]", mean[g.DET, TRACK], err[g.DET, TRACK], _ring_integral(0, 1, 60, 0))
    ok &= _check("vacuum: track in sphere R=15 [cm]", mean[g.SPHERE, TRACK], err[g.SPHERE, TRACK],
                 _ring_integral(g.R_IN, R))
    cav = (_flux_integral(lambda xx, yy: True, (-40, 40, -40, 40)) - _ring_integral(g.R_IN, R) - _ring_integral(0, rT))
    ok &= _check("vacuum: track in cavity [cm]", mean[g.CAVITY, TRACK], err[g.CAVITY, TRACK], cav)

    # 3. real materials, largest sphere: two estimators of the same quantity must agree in every material region
    #    E[collisions] = E[int Sigma_t dl],  E[absorptions] = E[int Sigma_a dl]   [MC Ch4 p.31-33]
    n = 200_000
    t0 = time.time()
    D1, D2 = _paired(n, R, rT, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT)
    print(f"  (material run, R = 15 cm: {n:.0e} histories in {time.time() - t0:.1f} s)")
    md, ed = stats(D1, D2, n)
    for r in (g.CD, g.BPE, g.FE, g.SPHERE, g.TARGET):
        ok &= _check(f"{g.NAMES[r]}: collisions - Sigma_t*l", md[r, 0], ed[r, 0], 0.0)
        ok &= _check(f"{g.NAMES[r]}: absorptions - Sigma_a*l", md[r, 1], ed[r, 1], 0.0)

    # 4. neutron balance and speed, no sphere and largest sphere
    for Rs in (0.0, 15.0):
        n = 100_000
        t0 = time.time()
        _, _, S1, S2, fates = run(n, Rs, rT, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT)
        dt = time.time() - t0
        mean, _ = stats(S1, S2, n)
        bal = mean[:, ABS].sum() - fates[0] / n
        ok &= _check(f"R = {Rs:4.1f}: sum of region absorptions - absorbed", bal, 1e-12, 0.0)
        print(f"     absorbed {fates[0] / n:.4f}, leaked {fates[1] / n:.4f}, "
              f"{mean[:, COLL].sum():.1f} collisions per history, {n / dt:,.0f} histories/s")

    # 5. implicit capture (W-weighted scores): the estimator pairs of check 3 must still agree. The expected
    #    absorption W Sa/St scored at each collision replaces the sampled one [MC Ch4 p.45]
    n = 100_000
    t0 = time.time()
    D1, D2 = _paired(n, R, rT, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT, True)
    print(f"  (implicit capture, R = 15 cm: {n:.0e} histories in {time.time() - t0:.1f} s)")
    md, ed = stats(D1, D2, n)
    for r in (g.CD, g.BPE, g.FE, g.SPHERE, g.TARGET):
        ok &= _check(f"implicit, {g.NAMES[r]}: W(collisions - Sigma_t*l)", md[r, 0], ed[r, 0], 0.0)
        ok &= _check(f"implicit, {g.NAMES[r]}: W(absorptions - Sigma_a*l)", md[r, 1], ed[r, 1], 0.0)

    # 6. correlated sampling: the same seeds give exactly the same histories (so the same sums)
    a1 = run(20_000, R, rT, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT, False, True, 7)[0]
    a2 = run(20_000, R, rT, E_tab, F_tab, MATS, REG_MAT, LEV, ACT_E, ACT, False, True, 7)[0]
    ok &= _check("correlated: max |difference| of two identical runs", float(np.abs(a1 - a2).max()), 0.0, 0.0)
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if validate() else 1)
