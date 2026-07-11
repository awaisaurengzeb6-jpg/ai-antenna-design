# AI-Accelerated Microstrip Patch Antenna Design

**From my undergraduate research on Compact CPW-Fed UWB Antennas to applying
machine learning for instant antenna design.**

## Overview

Traditional antenna design is iterative: an engineer calculates initial patch
dimensions using analytical formulas, simulates the design in EM software
(HFSS/CST), checks whether the resonant frequency and bandwidth hit the
target, then adjusts and re-simulates — often several rounds per design.

This project trains a machine learning model to solve the **inverse design
problem** directly: given a target frequency and substrate properties, predict
the patch dimensions and expected bandwidth **instantly**, removing most of
the manual iteration.

## How it works

1. **`antenna_physics.py`** — implements the standard rectangular microstrip
   patch antenna design equations (Balanis, *Antenna Theory*), including
   fringing-field corrections for effective dielectric constant and length
   extension.
2. **`generate_dataset.py`** — sweeps 8,000 realistic combinations of target
   frequency (1–6 GHz), substrate dielectric constant (2.2–4.4, covering
   common substrates like Rogers RT/duroid and FR4), and substrate height
   (0.5–3.0 mm), computing the resulting patch dimensions and bandwidth using
   the physics equations above.
3. **`train_model.py`** — trains a Random Forest Regressor to predict
   `(patch length, patch width, bandwidth)` from `(target frequency,
   dielectric constant, substrate height)`.
4. **`visualize_results.py`** — plots predicted vs. actual values on held-out
   test data.

## Results

| Output | MAE | R² |
|---|---|---|
| Patch Length (mm) | 0.23 | 0.9996 |
| Patch Width (mm) | 0.24 | 0.9997 |
| Bandwidth (%) | 0.23 | 0.9746 |

**Example — 2.4 GHz WiFi antenna on FR4 (εr = 4.4, h = 1.6 mm):**

| | Length (mm) | Width (mm) | Bandwidth (%) |
|---|---|---|---|
| ML Prediction | 29.78 | 38.35 | 1.21 |
| Physics Ground Truth | 29.44 | 38.04 | 1.27 |

The model predicts dimensions within a fraction of a millimetre of the
analytical solution — instantly, instead of via manual calculation.

![Prediction accuracy](data/prediction_accuracy.png)

## Why this matters

This is a **surrogate model** approach: instead of running expensive EM
simulations for every design iteration, a trained ML model can approximate
the design space and narrow down candidate dimensions before final
verification in HFSS/CST. This mirrors how surrogate modelling is used in
real antenna and RF engineering workflows to cut simulation time.

## Background

This project builds directly on my undergraduate research, *"Design and
Parametric Analysis of a Compact CPW-Fed UWB Antenna,"* where antenna
geometry was optimised manually against simulation results. This project
revisits that same design problem using a data-driven approach.

## Next steps

- Extend beyond rectangular patch antennas to CPW-fed UWB geometries
  (matching my original research) using simulated or EM-solver-generated data
- Replace the analytical dataset with real HFSS/CST simulation sweeps for
  higher-fidelity training data
- Build a simple web interface for interactive "enter target frequency, get
  a design" use

## Tech stack

Python · pandas · scikit-learn · matplotlib

## Author

Awais Aurengzeb — Professional Engineer (Telecommunications), Engineers
Australia Assessed · [LinkedIn](https://www.linkedin.com/in/awais-aurengzeb-1948a8156)
