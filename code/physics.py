"""
Collision physics of the analog game (A4, A13, A16, A17).
  sample_tau()  -> optical length to the next collision, tau = -ln(xi)  [MC Ch4 p.15]
  collide(E, u, v, w, S, awr, ids, LEV) -> (i, x, E', u', v', w')
      S   = Sigma_nuc of the material at E, shape (nuclides, 5)   (materials.py)
      i   = nuclide chosen (row of S), x = reaction: 0 elastic, 1 inelastic, 2 capture, 3 charged, 4 other
      x >= 2: absorbed, the history ends (A17: "other" counted as absorption); E, u, v, w are returned unchanged.
Kinematics: isotropic in the CM (A4) [NR Ch7 p.7-9]. Every scattering = "the neutron leaves the CM with
kinetic energy e_out, in an isotropic direction", then back to the lab (cm_to_lab):
  elastic       e_out = (A/(A+1))^2 E
  level (51-90) e_out = (A/(A+1))^2 (E + (A+1)/A Q)
  continuum 91  e_out from an evaporation spectrum (A13)
  elastic below E_FG = 400 kT: free-gas target motion (A16).
Units: E in eV, neutron mass = 1, so a speed is sqrt(2E).
Run:  python physics.py   (validation)
"""
import numpy as np
from numba import njit
from numba.typed.typedlist import List      # direct path: Pylance cannot resolve numba.typed's lazy "List"

from prepare_xs import NUCLIDES, OUT as XS_FILE

KT = 8.617333262e-5 * 294.0     # k_B T at 294 K [eV]
E_FG = 400.0 * KT               # free-gas threshold, 10.1 eV (A16)
A_PER_EV = 1.0 / 8.0e6          # level-density parameter a = A/8 per MeV = A * A_PER_EV per eV (A13)


# ------------------------------- data ---------------------------------------------------------
def load_levels():
    """Inelastic levels of every nuclide, in the order of prepare_xs.NUCLIDES (= global nuclide id):
    (grid E, xs per level (levels x points), Q per level [eV], MT per level)."""
    d = np.load(XS_FILE)
    LEV = List()
    for n in NUCLIDES:
        LEV.append((np.ascontiguousarray(d[f"{n}_lev_E"]), np.ascontiguousarray(d[f"{n}_lev_xs"]),
                    np.ascontiguousarray(d[f"{n}_lev_Q"]), np.ascontiguousarray(d[f"{n}_lev_mt"])))
    return LEV


def global_ids(nuclide_names):
    """Global id of each nuclide of a material (materials.py "nuclides" array)."""
    return np.array([NUCLIDES.index(str(n)) for n in nuclide_names], dtype=np.int64)


# ------------------------------- sampling tools -----------------------------------------------
@njit(cache=True)
def sample_tau():
    """Optical length to the next collision, tau = -ln(xi) [MC Ch4 p.15]. 1 - xi lies in (0, 1]: never ln(0)."""
    return -np.log(1.0 - np.random.random())


@njit(cache=True)
def pick(p):
    """Discrete inversion [MC Ch1 p.8]: index k with probability p[k] / sum(p)."""
    xi = np.random.random() * p.sum()
    c = 0.0
    for k in range(len(p)):
        c += p[k]
        if xi < c:
            return k
    return len(p) - 1                    # only reached through rounding


@njit(cache=True)
def rotate(u, v, w, mu, psi):
    """Direction at angle arccos(mu) from (u, v, w), azimuth psi."""
    s = np.sqrt(max(0.0, 1.0 - mu * mu))
    t = np.sqrt(max(0.0, 1.0 - w * w))
    if t < 1e-10:                        # (u, v, w) along z: the formula divides by t
        return s * np.cos(psi), s * np.sin(psi), mu * w
    c, sn = np.cos(psi), np.sin(psi)
    u2 = mu * u + s * (u * w * c - v * sn) / t
    v2 = mu * v + s * (v * w * c + u * sn) / t
    w2 = mu * w - s * c * t
    n = np.sqrt(u2 * u2 + v2 * v2 + w2 * w2)     # removes the rounding drift over many collisions
    return u2 / n, v2 / n, w2 / n


# ------------------------------- kinematics ---------------------------------------------------
@njit(cache=True)
def cm_to_lab(E, A, e_out, u, v, w):
    """Target at rest. The neutron leaves the CM with kinetic energy e_out, mu_c = 2 xi - 1 (isotropic, A4).
    Lab:  E' = E/(A+1)^2 + e_out + 2 mu_c sqrt(E e_out)/(A+1),
                                          mu_L = (sqrt(E)/(A+1) + mu_c sqrt(e_out)) / sqrt(E')."""
    mu_c = 2.0 * np.random.random() - 1.0
    a = np.sqrt(E) / (A + 1.0)           # CM motion: V_G^2 / 2 = E / (A+1)^2
    b = np.sqrt(e_out)
    E2 = a * a + b * b + 2.0 * mu_c * a * b
    if E2 <= 0.0:                        # only if a = b and mu_c = -1 exactly
        return 0.0, u, v, w
    mu_L = (a + mu_c * b) / np.sqrt(E2)
    u2, v2, w2 = rotate(u, v, w, mu_L, 2.0 * np.pi * np.random.random())
    return E2, u2, v2, w2


@njit(cache=True)
def e_out_level(E, A, Q):
    """CM energy of the neutron after exciting a level of energy -Q (Q = 0: elastic)."""
    return max(0.0, (A / (A + 1.0)) ** 2 * (E + (A + 1.0) / A * Q))


@njit(cache=True)
def e_out_evaporation(E, A, Q):
    """Continuum (MT 91), A13: p(e) ~ e exp(-e/Theta), Theta = sqrt(U/a), U = E_cm + Q available energy.
    e = -Theta ln(xi1 xi2) (Gamma(2)), rejected above the kinematic maximum e_max = A/(A+1) U."""
    U = A / (A + 1.0) * E + Q
    if U <= 0.0:
        return 0.0
    theta = np.sqrt(U / (A * A_PER_EV))
    e_max = A / (A + 1.0) * U
    while True:
        e = -theta * np.log((1.0 - np.random.random()) * (1.0 - np.random.random()))
        if e <= e_max:
            return e


@njit(cache=True)
def elastic_free_gas(E, A, u, v, w):
    """Elastic scattering on a moving target, Maxwellian at 294 K (A16).
    1) target speed and angle from f(x, mu_t) ~ |v - V| x^2 exp(-x^2), by rejection (x = beta V, y = beta v);
    2) isotropic scattering in the CM of the pair; 3) back to the lab."""
    vn = np.sqrt(2.0 * E)
    beta = np.sqrt(A / (2.0 * KT))
    y = beta * vn
    p1 = y * np.sqrt(np.pi) / (y * np.sqrt(np.pi) + 2.0)        # weight of the x^2 exp(-x^2) part
    while True:
        if np.random.random() < p1:      # x^2 ~ Gamma(3/2)
            c = np.cos(0.5 * np.pi * np.random.random())
            x2 = -np.log(1.0 - np.random.random()) - np.log(1.0 - np.random.random()) * c * c
        else:                            # x^2 ~ Gamma(2)
            x2 = -np.log((1.0 - np.random.random()) * (1.0 - np.random.random()))
        x = np.sqrt(x2)
        mu_t = 2.0 * np.random.random() - 1.0
        if np.random.random() * (x + y) < np.sqrt(max(0.0, x2 + y * y - 2.0 * x * y * mu_t)):
            break
    V = x / beta
    tu, tv, tw = rotate(u, v, w, mu_t, 2.0 * np.pi * np.random.random())     # target direction
    # CM velocity, and the neutron speed in the CM (unchanged by an elastic collision)
    gx, gy, gz = (vn * u + A * V * tu) / (A + 1.0), (vn * v + A * V * tv) / (A + 1.0), (vn * w + A * V * tw) / (A + 1.0)
    vc = np.sqrt((vn * u - gx) ** 2 + (vn * v - gy) ** 2 + (vn * w - gz) ** 2)
    mu = 2.0 * np.random.random() - 1.0                           # new isotropic direction in the CM
    phi = 2.0 * np.pi * np.random.random()
    s = np.sqrt(1.0 - mu * mu)
    px, py, pz = gx + vc * s * np.cos(phi), gy + vc * s * np.sin(phi), gz + vc * mu
    sp = np.sqrt(px * px + py * py + pz * pz)
    return 0.5 * sp * sp, px / sp, py / sp, pz / sp


@njit(cache=True)
def level_xs(E, grid, xs):
    """Cross section of every level at E (linear interpolation on the nuclide's level grid)."""
    k = np.searchsorted(grid, E, side="right") - 1
    k = min(max(k, 0), len(grid) - 2)
    f = min(max((E - grid[k]) / (grid[k + 1] - grid[k]), 0.0), 1.0)
    return xs[:, k] + f * (xs[:, k + 1] - xs[:, k])


# ------------------------------- one collision ------------------------------------------------
@njit(cache=True)
def collide(E, u, v, w, S, awr, ids, LEV, scatter_only=False):
    """Analog collision [MC Ch4 p.16]: nuclide i with prob. N_i sigma_t,i / Sigma_t, then reaction x with
    prob. sigma_x,i / sigma_t,i, then the outgoing energy and direction.
    scatter_only=True (implicit capture, MC Ch4 p.45): the collision is a scattering by construction, so nuclide i
    with prob. Sigma_s,i / Sigma_s and reaction (elastic or inelastic) with prob. sigma_x,i / sigma_s,i; the weight
    factor Sigma_s/Sigma_t is applied by the caller (transport.history)."""
    if scatter_only:
        i = pick(S[:, :2].sum(axis=1))
        x = pick(S[i, :2])
    else:
        i = pick(S.sum(axis=1))
        x = pick(S[i])
    if x >= 2:                           # capture, charged-particle, other (A17): absorbed
        return i, x, E, u, v, w
    A = awr[i]
    if x == 0:                           # elastic
        if E < E_FG:
            E2, u2, v2, w2 = elastic_free_gas(E, A, u, v, w)
        else:
            E2, u2, v2, w2 = cm_to_lab(E, A, e_out_level(E, A, 0.0), u, v, w)
    else:                                # inelastic: level l with prob. sigma_l / sigma_in
        grid, xs, Q, mt = LEV[ids[i]]
        l = pick(level_xs(E, grid, xs))
        if mt[l] == 91:
            e_out = e_out_evaporation(E, A, Q[l])
        else:
            e_out = e_out_level(E, A, Q[l])
        E2, u2, v2, w2 = cm_to_lab(E, A, e_out, u, v, w)
    return i, x, E2, u2, v2, w2


# ------------------------------- validation ---------------------------------------------------
def _check(name, mean, err, exact):
    ok = abs(mean - exact) < 4 * err + 1e-12
    print(f"  {name:44s}: {mean:.5g} +- {err:.2g}   exact {exact:.5g}  {'OK' if ok else 'FAIL'}")
    return ok


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _many_tau(n):
    t = np.empty(n)
    for k in range(n):
        t[k] = sample_tau()
    return t


@njit(cache=True)
def _many_rotations(n):
    """max | |O'| - 1 | and max | O.O' - mu | over n random rotations."""
    e1 = e2 = 0.0
    for _ in range(n):
        mu0 = 2 * np.random.random() - 1
        p0 = 2 * np.pi * np.random.random()
        s0 = np.sqrt(1 - mu0 * mu0)
        u, v, w = s0 * np.cos(p0), s0 * np.sin(p0), mu0
        mu = 2 * np.random.random() - 1
        u2, v2, w2 = rotate(u, v, w, mu, 2 * np.pi * np.random.random())
        e1 = max(e1, abs(u2 * u2 + v2 * v2 + w2 * w2 - 1))
        e2 = max(e2, abs(u * u2 + v * v2 + w * w2 - mu))
    return e1, e2


@njit(cache=True)
def _many_scatter(n, E, A, e_out):
    """n scatterings from E along +x: lab energies and lab cosines."""
    Es, mus = np.empty(n), np.empty(n)
    for k in range(n):
        Es[k], mus[k], _, _ = cm_to_lab(E, A, e_out, 1.0, 0.0, 0.0)
    return Es, mus


@njit(cache=True)
def _many_evap(n, E, A, Q):
    e = np.empty(n)
    for k in range(n):
        e[k] = e_out_evaporation(E, A, Q)
    return e


@njit(cache=True)
def _thermal_chains(n, m, E0, A):
    """n independent neutrons, m free-gas collisions each from E0: final energies."""
    out = np.empty(n)
    for k in range(n):
        E, u, v, w = E0, 1.0, 0.0, 0.0
        for _ in range(m):
            E, u, v, w = elastic_free_gas(E, A, u, v, w)
        out[k] = E
    return out


@njit(cache=True)
def _many_collisions(n, E, S, awr, ids, LEV):
    counts = np.zeros(S.shape)
    for _ in range(n):
        i, x, _, _, _, _ = collide(E, 0.0, 0.0, 1.0, S, awr, ids, LEV)
        counts[i, x] += 1
    return counts


def validate():
    from math import erf
    from scipy.integrate import quad
    import materials as m
    xs = np.load(XS_FILE)
    LEV = load_levels()
    _seed(2026)
    n, ok = 1_000_000, True

    t = _many_tau(n)
    ok &= _check("free flight: E[tau]", t.mean(), t.std() / np.sqrt(n), 1.0)
    e1, e2 = _many_rotations(n)
    ok &= _check("rotation: max ||O'| - 1|", e1, 1e-12, 0.0)
    ok &= _check("rotation: max |O.O' - mu|", e2, 1e-12, 0.0)

    # elastic on a target at rest [NR Ch7 p.9, p.13]: E'/E uniform on [alpha, 1], mean mu_L = 2/(3A)
    for nuc in ("H1", "C12", "Fe56"):
        A = float(xs[f"{nuc}_awr"])
        alpha = ((A - 1) / (A + 1)) ** 2
        Es, mus = _many_scatter(n, 1e6, A, e_out_level(1e6, A, 0.0))
        r = Es / 1e6
        ok &= _check(f"elastic {nuc}: E[E'/E] = (1+alpha)/2", r.mean(), r.std() / np.sqrt(n), (1 + alpha) / 2)
        ok &= _check(f"elastic {nuc}: E[mu_L] = 2/(3A)", mus.mean(), mus.std() / np.sqrt(n), 2 / (3 * A))
        ok &= _check(f"elastic {nuc}: min E'/E >= alpha", min(r.min() - alpha, 0.0), 1e-9, 0.0)

    # first level of Fe-56 at 2 MeV: E[E'] = E/(A+1)^2 + e_out (E[mu_c] = 0)
    A, Q = float(xs["Fe56_awr"]), float(xs["Fe56_lev_Q"][0])
    e_out = e_out_level(2e6, A, Q)
    Es, _ = _many_scatter(n, 2e6, A, e_out)
    ok &= _check("level 1 Fe-56, 2 MeV: E[E'] [MeV]", Es.mean() / 1e6, Es.std() / np.sqrt(n) / 1e6,
                 (2e6 / (A + 1) ** 2 + e_out) / 1e6)
    ok &= _check("threshold of level 1 Fe-56 [MeV]", -(A + 1) / A * Q / 1e6, 1e-4,     # vs first E with sigma > 0
                 float(xs["Fe56_lev_E"][1]) / 1e6)

    # continuum of Fe-56 at 5 MeV: mean of the truncated e exp(-e/Theta)
    Q91 = float(xs["Fe56_lev_Q"][-1])
    U = A / (A + 1) * 5e6 + Q91
    th, emax = np.sqrt(U / (A * A_PER_EV)), A / (A + 1) * U
    exact = quad(lambda e: e * e * np.exp(-e / th), 0, emax)[0] / quad(lambda e: e * np.exp(-e / th), 0, emax)[0]
    ev = _many_evap(n, 5e6, A, Q91)
    ok &= _check("continuum Fe-56, 5 MeV: E[e_out] [MeV]", ev.mean() / 1e6, ev.std() / np.sqrt(n) / 1e6, exact / 1e6)

    # free gas: after many collisions the energy at collision follows the stationary density of the chain,
    # pi(E) ~ (Maxwellian flux E exp(-E/kT)) x (effective cross section sigma_eff/sigma_0 = psi(y)/y), y = sqrt(A E/kT),
    # psi(y) = (y + 1/(2y)) erf(y) + exp(-y^2)/sqrt(pi)  (mean relative speed |v - V| in units of 1/beta)
    for nuc, coll in (("H1", 100), ("C12", 400)):
        A = float(xs[f"{nuc}_awr"])
        def pi(E):
            y = np.sqrt(A * E / KT)
            return E * np.exp(-E / KT) * ((y + 0.5 / y) * erf(y) + np.exp(-y * y) / np.sqrt(np.pi)) / y
        exact = quad(lambda E: E * pi(E), 0, 50 * KT)[0] / quad(pi, 0, 50 * KT)[0]
        Ef = _thermal_chains(20_000, coll, 1.0, A)
        ok &= _check(f"free gas {nuc}: mean E at collision [kT]", Ef.mean() / KT, Ef.std() / np.sqrt(len(Ef)) / KT,
                     exact / KT)

    # collision sampling in iron at 3 MeV: frequencies of (nuclide, reaction) vs Sigma_nuc / Sigma_t
    mats = m.load()
    Fe = mats["Fe"]
    S = np.ascontiguousarray(m.lookup(Fe["E"], Fe["Sigma_nuc"], 3e6))
    ids = global_ids(Fe["nuclides"])
    N = 400_000
    c = _many_collisions(N, 3e6, S, Fe["awr"], ids, LEV)
    p = S / S.sum()
    z = np.max(np.abs(c / N - p) / np.sqrt(p * (1 - p) / N + 1e-30))   # worst deviation, in standard deviations
    good = z < 4
    print(f"  {'collision Fe, 3 MeV: (nuclide, reaction) freq.':44s}: worst deviation {z:.2f} sigma (20 cells)"
          f"  {'OK' if good else 'FAIL'}")
    return ok & good


if __name__ == "__main__":
    raise SystemExit(0 if validate() else 1)
