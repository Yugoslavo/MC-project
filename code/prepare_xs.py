

from pathlib import Path
from typing import Any

import h5py
import numpy as np

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT = Path(__file__).resolve().parent.parent / "data" / "micro_xs_294K.npz"
TEMP = "294K"

NUCLIDES = ["H1", "C12", "C13", "B10", "B11",
            "Fe54", "Fe56", "Fe57", "Fe58",
            "Cd106", "Cd108", "Cd110", "Cd111", "Cd112", "Cd113", "Cd114", "Cd116",
            "Au197"]


def channel_of(mt):
    """Map an ENDF MT number to one of the channels used in the transport code."""
    if mt == 2:
        return "elastic"
    if 51 <= mt <= 91:
        return "inelastic"
    if mt == 102:
        return "capture"
    if 103 <= mt <= 117 or 600 <= mt <= 849:
        return "charged"
    if mt < 200:
        return "other"
    return None                       # MT > 200 (heating, damage, ...): not a reaction


# h5py returns Group | Dataset | Datatype for obj[key]; these helpers check which one we got,
# so that the type checker (Pylance) knows the type and a malformed file fails with a clear message.
def group(parent: h5py.Group, key: str) -> h5py.Group:
    obj = parent[key]
    if not isinstance(obj, h5py.Group):
        raise TypeError(f"{parent.name}/{key} is not an HDF5 group")
    return obj


def dataset(parent: h5py.Group, key: str) -> h5py.Dataset:
    """It gives us the microsection"""
    obj = parent[key]
    if not isinstance(obj, h5py.Dataset):
        raise TypeError(f"{parent.name}/{key} is not an HDF5 dataset")
    return obj


def read_array(ds: h5py.Dataset) -> np.ndarray:
    """Whole dataset as a float array."""
    return np.asarray(ds[()], dtype=float)


def attr(obj: h5py.Group | h5py.Dataset, name: str) -> Any:
    """Label which reactions it corresponds the MT value."""
    value: Any = obj.attrs[name]
    return np.asarray(value).item()
"""""
/<nuclide>                         Group
│  attrs: Z, A, atomic_weight_ratio, metastable
├── energy/                        Group
│     └── 294K, 0K, 600K, ...      Dataset: energy grid [eV], one per temperature
├── kTs/                           Group
│     └── 294K, ...                Dataset: kT [eV] of each temperature
├── reactions/                     Group
│     └── reaction_<MT>/           Group, one per reaction
│           │  attrs: mt, label, Q_value, redundant, center_of_mass
│           ├── 294K/xs            Dataset: σ(E) [b]   attrs: threshold_idx
│           ├── 600K/xs, ...       (other temperatures)
│           └── product_0, ...     Groups: outgoing particles (angles, energies)
└── urr/                           Group (only for some nuclides)
      └── 294K/energy, table       probability tables, unresolved resonances

"""""
"""""
dictionary
chans = {
  "elastic":   [0, 0, ..., 0],   # 25 073 zeros
  "inelastic": [0, 0, ..., 0],
  "capture":   [0, 0, ..., 0],
  "charged":   [0, 0, ..., 0],
  "other":     [0, 0, ..., 0],
}

"""""

def extract(nuclide):
    with h5py.File(RAW / f"{nuclide}.h5", "r") as f:
        g = group(f, nuclide)
        "group with each nuclide info : attrs, energy, reactions"
        E = read_array(dataset(g, f"energy/{TEMP}")) 
        "set of data with energy"
        chans = {c: np.zeros_like(E) for c in ["elastic", "inelastic", "capture", "charged", "other"]}

        used = {c: [] for c in chans}
        levels = []                                 # inelastic levels: (mt, Q [eV], i0, xs), for physics.py
        n_p = np.zeros_like(E)                      # (n,p) = MT 103, for the iron activation tally (A11)
        reactions = group(g, "reactions")
        "group with reactions_002 ..."
        for key in reactions.keys():
            r = group(reactions, str(key))
            mt = int(attr(r, "mt"))
            if mt == 103 and TEMP in r:             # kept although "redundant" (= sum of MT 600-649)
                xs = dataset(r, f"{TEMP}/xs")
                i0 = int(attr(xs, "threshold_idx"))
                s = read_array(xs)
                n_p[i0:i0 + len(s)] = s
            c = channel_of(mt)
            if c is None or attr(r, "redundant") or TEMP not in r:
                continue
            xs = dataset(r, f"{TEMP}/xs")
            "cross section data for the reaction"
            i0 = int(attr(xs, "threshold_idx"))     # the xs starts at E[i0] (threshold reactions)
            s = read_array(xs)
            chans[c][i0:i0 + len(s)] += s
            used[c].append(mt)
            if c == "inelastic":
                levels.append((mt, float(attr(r, "Q_value")), i0, s))
        chans["total"] = np.sum([chans[c] for c in used], axis=0)
        awr = float(attr(g, "atomic_weight_ratio"))
    return E, chans, awr, used, level_table(E, levels), n_p


def level_table(E, levels):
    """Inelastic levels (MT 51-91) of one nuclide on its own grid, from one point below the lowest threshold
    (where every level is 0) to the end. Rows sum to the "inelastic" channel. No level (H-1): empty table."""
    levels.sort()
    if not levels:
        return E[:1], np.zeros((0, 1)), np.zeros(0), np.zeros(0, dtype=np.int64)
    m = max(min(i0 for _, _, i0, _ in levels) - 1, 0)
    xs = np.zeros((len(levels), len(E) - m))
    for j, (_, _, i0, s) in enumerate(levels):
        xs[j, i0 - m:i0 - m + len(s)] = s
    Q = np.array([q for _, q, _, _ in levels])
    mt = np.array([mt for mt, _, _, _ in levels], dtype=np.int64)
    return E[m:], xs, Q, mt


def main():
    out = {}
    for n in NUCLIDES:
        E, ch, awr, used, (lev_E, lev_xs, lev_Q, lev_mt), n_p = extract(n)
        out[f"{n}_E"] = E
        out[f"{n}_awr"] = np.array(awr)
        for c, s in ch.items():
            out[f"{n}_{c}"] = s
        out[f"{n}_lev_E"], out[f"{n}_lev_xs"] = lev_E, lev_xs      # inelastic levels (physics.py)
        out[f"{n}_lev_Q"], out[f"{n}_lev_mt"] = lev_Q, lev_mt
        out[f"{n}_np"] = n_p                                       # (n,p), MT 103 (tallies.py, A11)
        def th(s, E=E):
            return float(np.interp(0.0253, E, s))
        print(f"{n:6s} A={awr:8.3f} pts={len(E):6d}  sigma(0.0253 eV): "
              f"tot={th(ch['total']):9.3f} el={th(ch['elastic']):8.3f} "
              f"cap={th(ch['capture']):9.3f} chg={th(ch['charged']):8.2f} b   "
              f"MTs: inel {len(used['inelastic'])}, chg {used['charged'][:4]}, other {used['other']}")
    np.savez_compressed(OUT, **out)
    print("written", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
