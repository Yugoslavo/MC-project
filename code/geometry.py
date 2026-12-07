"""
2D z-invariant geometry (A1; regions built from simple surfaces).
  region(x, y, R_sph, r_T)      -> region id of the point (cm, origin at the target T)
  distance(x, y, u, v, R_sph, r_T) -> distance along the 3D direction (u, v, w) to the next surface
Using the 3D direction cosines u, v directly gives the 3D path length (x + t u = c), so no
1/sqrt(u^2+v^2) conversion is needed. R_sph = 0: no Bonner cylinder.
A10: 1 mm Cd lines the whole cavity, hatch included, inside the 10 cm.
Run:  python geometry.py   (validation: area check, ray check, region map -> ../results/geometry_map.png)
"""
import numpy as np
from numba import njit

OUT, CAVITY, RECESS, BOX, DET, CD, BPE, FE, SPHERE, TARGET = range(10)
NAMES = ["out", "cavity", "recess", "box", "detector", "Cd", "BPE", "Fe", "sphere", "target"]
MATERIAL = ["", "", "", "", "", "Cd", "BPE", "Fe", "PE", "Au"]   # "" = vacuum (materials.py names)
SPHERES = (0.0, 3.5, 6.0, 8.5, 15.0)    # outer radii of set2 [cm]; inner radius 1.25
R_IN, R_T, T_CD, X_R = 1.25, 0.05, 0.1, 70.0   # sphere inner radius, target radius (A9), Cd thickness, box end

# all surfaces of the problem: vertical lines x = c, horizontal lines y = c, circles (cx, cy, r)
XLINES = np.array([-50, -40 - T_CD, -40, -5 - T_CD, -5, 5, 5 + T_CD, 40, 40 + T_CD, 45, 50, 55, X_R], float)
YLINES = np.array([-50, -40 - T_CD, -40, -20, 20, 40, 40 + T_CD, 50], float)


@njit(cache=True) # This way the functions are compiled once and for all, 
#and can be called from the main code without numba overhead.

def region(x, y, R_sph, r_T):
    if (x - 60.0) ** 2 + y * y < 1.0:
        return DET
    if 55.0 <= x < X_R and abs(y) < 20.0:
        return BOX
    rho2 = x * x + y * y
    if rho2 < r_T * r_T:
        return TARGET
    if R_IN * R_IN < rho2 < R_sph * R_sph:
        return SPHERE
    if abs(x) < 40.0 and abs(y) < 40.0:
        return CAVITY
    if abs(x) < 5.0 and 40.0 <= y < 50.0:
        return RECESS
    if 45.0 <= x < 55.0 and abs(y) < 20.0:
        return FE
    if abs(x) >= 50.0 or abs(y) >= 50.0:
        return OUT
    if max(abs(x), abs(y)) < 40.0 + T_CD:                      # lining of the cavity (hatch included, A10)
        return CD
    if 5.0 <= abs(x) < 5.0 + T_CD and 40.0 <= y < 50.0:      # lining of the recess side walls
        return CD
    return BPE                                               # walls and PE part of the hatch


@njit(cache=True)
def _circle(x, y, u, v, cx, cy, r, eps):
    """Smallest t > eps with |(x,y) + t(u,v) - (cx,cy)| = r (inf if none)."""
    a = u * u + v * v
    if r <= 0.0 or a == 0.0:
        return np.inf
    dx, dy = x - cx, y - cy
    b = dx * u + dy * v
    disc = b * b - a * (dx * dx + dy * dy - r * r)
    if disc < 0.0:
        return np.inf
    sq = np.sqrt(disc)
    for t in ((-b - sq) / a, (-b + sq) / a):
        if t > eps:
            return t
    return np.inf


@njit(cache=True)
def distance(x, y, u, v, R_sph, r_T):
    """Distance to the nearest surface ahead. Some lines/circles are not region boundaries everywhere:
    stopping there is harmless (the transport just relocates and continues)."""
    eps = 1e-9
    d = np.inf
    if u != 0.0:
        for c in XLINES:
            t = (c - x) / u
            if eps < t < d:
                d = t
    if v != 0.0:
        for c in YLINES:
            t = (c - y) / v
            if eps < t < d:
                d = t
    d = min(d, _circle(x, y, u, v, 0.0, 0.0, r_T, eps), _circle(x, y, u, v, 0.0, 0.0, R_IN, eps),
            _circle(x, y, u, v, 0.0, 0.0, R_sph, eps), _circle(x, y, u, v, 60.0, 0.0, 1.0, eps))
    return d


# ------------------------------- validation --------------------------------------------------
@njit(cache=True)
def _count(reg, xs, ys, R_sph):
    return sum([region(xs[i], ys[i], R_sph, R_T) == reg for i in range(len(xs))])


def _area(reg, box, R_sph, n, rng):
    """Hit-or-miss area of region reg inside box (x0, x1, y0, y1) [MC Ch1]: area = box * hits / n."""
    x0, x1, y0, y1 = box
    hits = _count(reg, rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), R_sph)
    A = (x1 - x0) * (y1 - y0)
    return A * hits / n, A * np.sqrt(hits * (1 - hits / n)) / n


def check_areas(rng):
    R = 15.0
    exact = {   # analytic areas [cm2]
        "Cd": (CD, (-50, 50, -50, 50), (80 + 2 * T_CD) ** 2 - 80 ** 2 - 10 * T_CD + 2 * T_CD * (10 - T_CD)),
        "Fe": (FE, (40, 60, -25, 25), 10 * 40),
        "detector": (DET, (58, 62, -2, 2), np.pi),
        "sphere": (SPHERE, (-16, 16, -16, 16), np.pi * (R ** 2 - R_IN ** 2)),
        "target": (TARGET, (-0.06, 0.06, -0.06, 0.06), np.pi * R_T ** 2),
    }
    ok = True
    for name, (reg, box, A_ex) in exact.items():
        A, s = _area(reg, box, R, 8_000_000, rng)
        good = abs(A - A_ex) < 4 * s
        ok &= good
        print(f"  area {name:8s}: MC {A:.5g} +- {s:.2g}  exact {A_ex:.5g}  {'OK' if good else 'FAIL'}")
    return ok


def check_rays(rng, n=3000):
    """From random points/directions: step finely up to the computed distance d; the region must not change."""
    bad = 0
    for _ in range(n):
        R = rng.choice(SPHERES)
        x, y = rng.uniform(-50, 70), rng.uniform(-50, 50)
        mu, phi = rng.uniform(-1, 1), rng.uniform(0, 2 * np.pi)
        s = np.sqrt(1 - mu * mu)
        u, v = s * np.cos(phi), s * np.sin(phi)
        d = distance(x, y, u, v, R, R_T)
        if not np.isfinite(d):
            continue
        r0 = region(x + 1e-7 * u, y + 1e-7 * v, R, R_T)
        for t in np.linspace(1e-7, d - 1e-7, 200):
            if region(x + t * u, y + t * v, R, R_T) != r0:
                bad += 1
                break
    print(f"  rays: {n} random rays, {bad} cross a boundary before the computed distance  "
          f"{'OK' if bad == 0 else 'FAIL'}")
    return bad == 0


def plot_map(path, show=False):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    xs, ys = np.linspace(-55, 75, 1301), np.linspace(-55, 55, 1101)
    Z = np.array([[region(x, y, 15.0, 0.6) for x in xs] for y in ys])   # target enlarged to be visible
    cols = ["#d9d9d9", "white", "#f2f2f2", "#fafafa", "#7b3fb5", "#1f4fd1", "#7fbf7f", "#5aa9c9",
            "#f2a7c3", "#e08a00"]
    fig, ax = plt.subplots(figsize=(8, 6.2))
    ax.imshow(Z, origin="lower", extent=(xs[0], xs[-1], ys[0], ys[-1]), cmap=ListedColormap(cols),
              vmin=0, vmax=9, interpolation="nearest")
    for reg, (x, y) in {BPE: (-45, 0), CD: (-38.5, 30), FE: (50, 8), SPHERE: (0, -9), DET: (60, 3),
                        CAVITY: (-20, 20), RECESS: (0, 47), BOX: (63, -12), OUT: (62, 40)}.items():
        ax.text(x, y, NAMES[reg], fontsize=8, ha="center")
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    ax.set_title("Region map (R = 15 cm, target enlarged to 0.6 cm)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("map written to", path)
    if show:            # opens a window; the script waits until it is closed
        plt.show()


if __name__ == "__main__":
    import sys
    from pathlib import Path
    rng = np.random.default_rng(1)
    ok = check_areas(rng) & check_rays(rng)
    out = Path(__file__).resolve().parent.parent / "results"
    out.mkdir(exist_ok=True)
    plot_map(out / "geometry_map.png", show="--show" in sys.argv)   # python geometry.py --show
    raise SystemExit(0 if ok else 1)
