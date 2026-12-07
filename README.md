# Robot Coverage and Refueling

A deterministic Python simulation of robots that service a changing demand field, consume limited supplies and return to a shared depot. It explores coverage cost, demand reduction and the effect of limited refill capacity.

## Getting started

Python with NumPy, SciPy and Matplotlib.

Run from the repository root:

```sh
python -m pip install -r requirements.txt
python coverage_sim.py
```

## Project structure

`coverage_sim.py` contains the field, fleet and experiment logic. `architecture.drawio` contains an editable system diagram. Generated figures go to figs/.

## Configuration

Change fleet, demand-field and depot settings near the top of `coverage_sim.py`. The simulation uses a fixed random seed and saves figures to `figs/`.
