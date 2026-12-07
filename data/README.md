# Nuclear data

Cross sections: ENDF/B-VIII.0, pointwise at 294 K, in the OpenMC HDF5 format
(https://github.com/openmc-data-storage/ENDF-B-VIII.0-NNDC).

Put these 18 files in `data/raw/`:

H1, C12, C13, B10, B11, Fe54, Fe56, Fe57, Fe58, Cd106, Cd108, Cd110, Cd111, Cd112, Cd113, Cd114, Cd116, Au197
(`<name>.h5`).

Then `python prepare_xs.py` and `python materials.py` (in `code/`) build `micro_xs_294K.npz` and
`materials_294K.npz` here. The data files are not versioned (size).
