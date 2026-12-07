import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
XS_FILE = DATA / "micro_xs_294K.npz"
OUT_FILE = DATA / "materials_294K.npz"
NUMBERS = HERE.parent / "theory" / "numbers.json"

NA = 6.02214076e23          # Avogadro [1/mol] (SI 2019, exact)
BARN = 1e-24                # [cm^2]; N [1/cm3] * BARN = N [atoms/(b cm)]
CHANNELS = ("elastic", "inelastic", "capture", "charged", "other")

# Energy range of the tables. Every nuclide file covers 1e-5 eV .. 20 MeV (some go higher: Au 30 MeV,
# C-12 and Fe 150 MeV), so the union grid is cut at 20 MeV, the range common to all nuclides.
# Source above 20 MeV: 7.2e-6 of the neutrons; assumption A15.
E_MIN = 1e-5                # [eV]
E_MAX = 2e7                 # [eV]

#Atomic mass to compute number densities from mass fractions. The atomic weights are the IUPAC standard atomic weights [g/mol] (2019).
M = {"H": 1.008, "C": 12.011, "B": 10.81, "Fe": 55.845, "Cd": 112.414, "Au": 196.966570}  # IUPAC std atomic weights [g/mol]

AB = {  # atom fractions
    "B": {"B10": 0.199, "B11": 0.801},
    "C": {"C12": 0.9893, "C13": 0.0107},
    "H": {"H1": 1.0},           # H-2 (0.0115 %) neglected (A19)
    "Fe": {"Fe54": 0.05845, "Fe56": 0.91754, "Fe57": 0.02119, "Fe58": 0.00282},
    "Cd": {"Cd106": 0.0125, "Cd108": 0.0089, "Cd110": 0.1249, "Cd111": 0.1280,
           "Cd112": 0.2413, "Cd113": 0.1222, "Cd114": 0.2873, "Cd116": 0.0749},
    "Au": {"Au197": 1.0},
}
#C2H4
M_CH2 = M["C"] + 2 * M["H"]                          # polyethylene repeat unit (C2H4)_n = (CH2)_n
W_H_PE, W_C_PE = 2 * M["H"] / M_CH2, M["C"] / M_CH2  # mass fractions of H and C in PE

#Materials well be working with
MATERIALS = {   # name: (density [g/cm3], {element: mass fraction})
    "BPE": (0.95, {"H": 0.95 * W_H_PE, "C": 0.95 * W_C_PE, "B": 0.05}),  # borated PE, 5 wt% nat B (A12)
    "PE":  (0.95, {"H": W_H_PE, "C": W_C_PE}),                           # Bonner cylinders, C2H4
    "Cd":  (8.65, {"Cd": 1.0}),                                          # lining
    "Fe":  (7.874, {"Fe": 1.0}),                                         # hatch, iron part
    "Au":  (19.32, {"Au": 1.0}),                                         # target
}


def number_densities(mat):
    """{N = number of atoms of that isotope per (b·cm)
    N = {
        "H1":  0.07749,     # atoms/(b·cm)
        "C12": 0.03833,
        "C13": 0.000415,
        "B10": 0.000527,
        "B11": 0.00212,
    }
    """
    rho, wf = MATERIALS[mat] #density and mass fractions of the isotopes in the material
    N = {}
    for el, w in wf.items(): #isotope and mass fractions
        N_el = rho * w * NA / M[el] # number density of the element in atoms/cm3
        for iso, a in AB[el].items():
            N[iso] = N_el * a * BARN
    return N #dictionary 


def union_grid(nuclides, xs):
    """
    Interpolate all nuclides on a common energy grid, the union of all their grids, and cut it to [E_MIN, E_MAX].
    Output an array with the energy grid points (eV) of the union grid, sorted in ascending order, with no duplicates.

    """
    E = np.unique(np.concatenate([xs[f"{n}_E"] for n in nuclides]))
    # Only the high side is cut. No low cut: every file starts at 1e-5 eV, stored as 9.999999999999999e-06
    # (floating-point rounding), so a test E >= E_MIN would wrongly drop the first point of the grid.
    E = E[E <= E_MAX]
    if E[-1] < E_MAX:               # make sure the grid ends exactly at E_MAX
        E = np.append(E, E_MAX)
    return E


def build_material(mat, xs): #returns a dictionary with the material data
    """Tables of one material on its union grid (see the module docstring for the keys)."""
    N = number_densities(mat)
    nuclides = list(N)
    E = union_grid(nuclides, xs)
    Sigma_nuc = np.empty((len(nuclides), len(CHANNELS), len(E))) #3D array
    for i, n in enumerate(nuclides):
        for j, c in enumerate(CHANNELS): # (0, "elastic"), (1, "inelastic"), (2, "capture"), (3, "charged"), (4, "other")
            Sigma_nuc[i, j] = N[n] * np.interp(E, xs[f"{n}_E"], xs[f"{n}_{c}"]) 
            # xs is the cross-section data for the nuclide n and channel c, interpolated onto the union energy grid E
    Sigma = Sigma_nuc.sum(axis=0 )               # Sigma_x = sum over nuclides #3D array
    return {
        "E": E,
        "nuclides": np.array(nuclides),
        "N": np.array([N[n] for n in nuclides]),
        "awr": np.array([float(xs[f"{n}_awr"]) for n in nuclides]),
        "Sigma_nuc": Sigma_nuc,
        "Sigma": Sigma,
        "Sigma_t": Sigma.sum(axis=0),           # Sigma_t = sum over channels
    }


def lookup(E_grid, table, E): # table : any table defined on the E_grid
    """
    what are the Σ values at this exact energy E?
    Linear interpolation between the two grid points around E  
    
    """
    k = np.searchsorted(E_grid, E, side="right") - 1      # binary search: E_grid[k] <= E < E_grid[k+1]
    k = min(max(k, 0), len(E_grid) - 2)
    f = (E - E_grid[k]) / (E_grid[k + 1] - E_grid[k]) #interpolation
    return table[..., k] + f * (table[..., k + 1] - table[..., k])
    # returns the tables value at energy E 

def build_all():
    xs = np.load(XS_FILE)
    return {mat: build_material(mat, xs) for mat in MATERIALS}


def save(mats, path=OUT_FILE):
    out = {f"{mat}_{key}": val for mat, d in mats.items() for key, val in d.items()}
    np.savez_compressed(path, **out)


def load(path=OUT_FILE):
    """{material: {key: array}} as saved by save()."""
    d = np.load(path)
    mats = {}
    for mat in MATERIALS:
        mats[mat] = {key[len(mat) + 1:]: d[key] for key in d.files if key.startswith(mat + "_")}
    return mats


def check_against_theory(mats):
    """Validation test: same N and Sigma as an independent calculation stored in numbers.json (optional).

    the independent calculation interpolates each nuclide on its own grid; here we interpolate the union-grid
    tables. Both are exact lin-lin, so they must agree to rounding (relative difference ~1e-15).
    """
    if not NUMBERS.exists():
        print(f"check vs numbers.json skipped ({NUMBERS} not found)")
        return True
    ref = json.loads(NUMBERS.read_text())
    E_pts = {"0.0253eV": 0.0253, "0.5eV": 0.5, "4.9eV": 4.9, "1keV": 1e3, "100keV": 1e5,
             "1MeV": 1e6, "4.2MeV": 4.24e6}
    worst, n_checked = 0.0, 0

    def compare(key, value):
        nonlocal worst, n_checked
        r = ref[key]
        rel = abs(value - r) / abs(r) if r != 0 else abs(value)
        worst = max(worst, rel)
        n_checked += 1

    for mat, d in mats.items():
        for n, N in zip(d["nuclides"], d["N"]):
            compare(f"N_{mat}_{n}", N)
        for lab, E in E_pts.items():
            S = lookup(d["E"], d["Sigma"], E)              # (5,) channels at E
            compare(f"S_{mat}_{lab}_t", float(S.sum()))
            compare(f"S_{mat}_{lab}_s", float(S[0] + S[1]))  # elastic + inelastic
            compare(f"S_{mat}_{lab}_a", float(S[2] + S[3]))  # capture + charged
            compare(f"S_{mat}_{lab}_o", float(S[4]))
            compare(f"mfp_{mat}_{lab}", 1.0 / float(S.sum()))
    ok = worst < 1e-9
    print(f"check vs numbers.json: {n_checked} values, max relative difference {worst:.2e} -> "
          f"{'OK' if ok else 'FAILED'}")
    return ok


def main():
    mats = build_all()
    save(mats)
    print(f"written {OUT_FILE} ({OUT_FILE.stat().st_size / 1e6:.1f} MB)")
    for mat, d in mats.items():
        l_th = 1 / float(lookup(d["E"], d["Sigma_t"], 0.0253))
        print(f"  {mat:4s} {len(d['nuclides']):2d} nuclides, union grid {len(d['E']):6d} points, "
              f"mean free path at 0.0253 eV = {l_th:.4f} cm")
    # reload from disk, so the check also tests save()/load()
    if not check_against_theory(load()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
