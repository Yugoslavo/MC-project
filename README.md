# Monte Carlo simulation of a neutron cavity with Bonner cylinders

MATH-H410 Monte Carlo methods, ULB, academic year 2026-2027. Project code and results.
Assigned data: source2 (Am-Be), sphere set2 (outer diameters 7, 12, 17, 30 cm), target2 (Au-197).

The report describes the model, the assumptions (A1-A19, quoted in the code comments) and the flowcharts.

## Layout

```
code/      simulation (Python + numba)
results/   summaries (*.txt), run logs, figures (figures/), raw result arrays (npz/)
data/      nuclear data (not versioned, see data/README.md)
```

| File | Role |
|---|---|
| `prepare_xs.py` | reads the ENDF/B-VIII.0 HDF5 files, writes the microscopic cross sections and inelastic levels |
| `materials.py` | number densities and macroscopic cross sections of BPE, PE, Cd, Fe, Au |
| `geometry.py` | 2D regions, distance to the next surface, geometry map |
| `source.py` | Am-Be energy spectrum (tabulated CDF inversion), isotropic emission |
| `physics.py` | collision: nuclide and reaction, elastic/inelastic kinematics, evaporation, free gas |
| `tallies.py` | task scores: Au capture, counts at D, iron activation profile, hollow spectrum |
| `transport.py` | history loop: analog, implicit capture + Russian roulette, correlated sampling |
| `run_analog.py` | tasks 1a, 1b, 1c and the spectrum with the target (analog, 10^7 histories per configuration) |
| `run_vr.py` | task 2: implicit capture and correlated sampling against analog, FOM and gains |
| `run_spectrum.py` | spectrum diagnostic: spectrum at the target position without the sample |
| `plots.py` | figures of `results/figures/` |

## Running

Python 3.11 or later, then `pip install -r requirements.txt`. Get the nuclear data (`data/README.md`), then from `code/`:

```
python prepare_xs.py            # data/micro_xs_294K.npz
python materials.py             # data/materials_294K.npz
python geometry.py              # self-tests (also source.py, physics.py, tallies.py, transport.py)
python run_analog.py [N]        # default N = 1e7 per configuration
python run_vr.py [N]            # default N = 2e6 per configuration and mode
python run_spectrum.py run <k>  # k = 0..4, then: python run_spectrum.py report
python plots.py
```

Each module run on its own executes its validation tests (exit code 0 if all pass).
The saved results in `results/` are those of the report.
