# SAGE: Synthetic Aging for a Grid Environment

SAGE simulates the hourly operation of a fleet of grid-scale battery modules over their whole service life and records each module's true state of health beside the signals a battery management system would measure. It generates electricity prices and weather, forecasts them imperfectly, chooses one shared daily charging and discharge schedule from a simulated reference battery, and lets each module follow that schedule within its own capacity, efficiency and temperature limits.

The model and its verification are described in:

> S. J. Harris, P. Esquivel and P. Gasper, "SAGE: Synthetic Aging for a Grid Environment" (submitted to *Batteries*).

This repository holds the exact code and parameters that produced every number in that paper.

## Files

| File | What it is |
|---|---|
| `SAGE.ipynb` | The simulator, a Jupyter notebook of 15 cells. |
| `sage_params.csv` | Every parameter of the baseline configuration: 6,100 kWh and 1,000 kW per module, four-hour discharge, degradation-aware charging, retirement at 80% state of health, 1,000 modules, 25 years. The calibrated degradation price is in this file. |
| `parameter_provenance.csv` | For each parameter, its source, derivation or the reason it was chosen. The notebook refuses to run if a parameter lacks a record. |
| `check_provenance.py` | The check the notebook runs against `parameter_provenance.csv`. |
| `calibration.json` | The record of the degradation-price calibration, with the SHA-256 digests of the four files above. |
| `variants/sage_params_price_only.csv` | The price-only charging arm. It differs from `sage_params.csv` only in `charge_scheduler`. |
| `variants/sage_params_two_hour.csv` | The two-hour arm. It differs only in `num_discharge_hours`. |
| `run_sage.py` | Command-line runner used for the paper's runs (see below). |
| `production_scripts/` | The runner and calibration scripts exactly as they ran for the paper, kept as a record. `run_sage.py` is `run_revision.py` with one restriction removed: the production copy refused to run on any computer except the one assigned to the paper's runs. |
| `example/` | Expected outputs of a three-module test run (see below). |

## Requirements

Python 3.13 with NumPy 2.5 and pandas 3.0 (`pip install -r requirements.txt`). Jupyter is needed only to run the notebook interactively. No graphics processor is needed.

## Running

**The paper's configuration, from the command line.** From this folder:

```
python run_sage.py --mode fleet --scenario baseline --out runs/baseline
python run_sage.py --mode fleet --scenario price    --out runs/price_only
python run_sage.py --mode fleet --scenario two_hour --out runs/two_hour
```

Each command checks the four baseline files against the digests in `calibration.json` before it starts, writes a new output folder, and refuses to overwrite one that exists. On the 8-core laptop that produced the paper's fleets (Intel Core Ultra 7 258V, 32 GB), with the three arms running at once, each 1,000-module fleet took about 2 to 3 hours to simulate and a similar time again to write its complete hourly records (Section 3.5 of the paper).

**A short test.** `--mode pilot --fleet-size 3` runs the full 25-year schedule for the first three modules only, in a few minutes:

```
python run_sage.py --mode pilot --fleet-size 3 --out runs/pilot3
```

Its `sage_fleet_lifespans.csv` should match `example/expected_sage_fleet_lifespans_3modules.csv`, which equals the first three rows of the paper's degradation-aware fleet.

**Recalibrating the degradation price.** `python run_sage.py --mode calibrate --out runs/calibration` repeats the fixed-point calibration. The paper's calibration used `production_scripts/calibrate_bracketed.py`, which continues by bisection if the fixed-point iteration cycles; its record is `calibration.json`.

**Interactively, or with your own parameters.** Open `SAGE.ipynb` in Jupyter in this folder and run all cells. To run a different configuration, copy `sage_params.csv`, change it, and set the shell variable `SAGE_PARAMS_FILE` to the copy's path before starting Jupyter. The notebook always checks the provenance of the baseline file beside it and records the effective parameters of the variant in its output. Outputs are written beside the parameter file in use.

## Outputs

| File | Contents |
|---|---|
| `sage_fleet_lifespans.csv` | One row per module: service life, whether it retired or reached the horizon, its position in the rack, its quality factor and its baseline temperature. |
| `sage_scenario_for_twinbess.csv` | The hourly record of the last simulated module: realized and forecast prices and temperatures, true and measured state of charge, state of health, cell temperature, current and terminal voltage, power, revenue and the components of capacity loss. |
| `sage_single_asset_trajectory.csv` | Monthly state of health, calendar and cycling loss and cumulative energy of module 0. |
| `hourly_records/` | The complete hourly record of each of the first `hourly_records_kept` modules, one compressed CSV per module, in the same columns as `sage_scenario_for_twinbess.csv`. |
| `sage_fleet_data.pkl` | Per-module summaries and monthly histories, the shared hourly prices and weather and the model metadata, in one Python pickle. Load a pickle only from a source you trust. |
| `sage_params_snapshot.json`, `sage_output_schema.json` | The effective parameters, and the definitions of the model choices and output fields that identify the configuration. |
| `shared_schedule_audit.csv` | The daily schedule decisions and the reference battery's state at each. |
| `run_initialization.json`, `timing.json`, `completion.json` | Run records. A run is finished when `completion.json` exists. |

The outputs of the paper's runs are archived at Zenodo (see below).

## Data

The simulated fleets reported in the paper (degradation-aware and price-only four-hour fleets and the two-hour fleet, 1,000 modules each), with the calibration record and the scoring outputs, are archived at Zenodo: DOI 10.5281/zenodo.25431476 (https://doi.org/10.5281/zenodo.25431476). The archive holds each fleet's per-module summaries, monthly histories, shared hourly prices and weather and run records. The complete hourly records of all 1,000 modules come to 18 to 27 GB per fleet, about 64 GB in all; every run is seeded, so the commands above regenerate them.

## Citing

Please cite the paper and the archived software version; `CITATION.cff` gives both.

## License

BSD 3-Clause License. Copyright (c) 2026, The Regents of the University of California, through Lawrence Berkeley National Laboratory. See `LICENSE`.

## Funding

This material is based upon work supported by the U.S. Department of Energy, Office of Electricity (OE), Energy Storage Division.
