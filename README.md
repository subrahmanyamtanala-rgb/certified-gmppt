# BS-AP&O GMPPT — simulation code, raw results and figure/table scripts

Code behind the paper *Certified global maximum power point tracking under partial shading: a monotonicity-bounded binary search with adaptive perturb and observe* (S. Tanala, ANITS). Every number in the paper comes from the CSV files in `data_rev/`, which the scripts below regenerate with fixed random seeds.

Repository: https://github.com/subrahmanyamtanala-rgb/certified-gmppt · Archive: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25300012.svg)](https://doi.org/10.5281/zenodo.25300012) · Licence: MIT (see `LICENSE`, `CITATION.cff`).

## Contents
| File | What it does |
|---|---|
| `gmppt_sim.py` | PV module (single-diode KC200GT, Villalva et al. 2009) with Newton-solved bypass diode; series–parallel arrays with blocking diodes; averaged and quasi-static converter models; sensor model; all trackers: `ConvPO`, `ConvINC`, `FullScan`, `Scan08Voc`, `Scan08VocE` (enhanced 0.8Voc), `PSO`, `GWO`, `DE`, and the proposed `BSAPO` |
| `boost_sw.c`, `switching.py` | Switching-level boost converter (20 kHz PWM, 0.25 µs step, digital cascaded PI with one-period delay, 12-bit ADC, anti-alias filters, DC link through 0.5 Ω) with optional reference slew-rate limit, current-reference limit and cycle-by-cycle peak-current limit. Compiled on first use with `gcc -O3` |
| `bench.py` | Tracker factory, random-pattern generator, run metrics, Wilson intervals, summaries |
| `run_revision.py` | Experiments A–E: Monte Carlo over 4–20-module strings, sensor errors, boundary/budget/parameter/seed studies, array configurations, dynamic shading and change detectors |
| `run_revision2.py` | Enhanced 0.8Voc baseline (A2, D2, E2), certificate validity under Gaussian noise (C5), adaptive P&O stability (G) |
| `run_switching.py` | Switching-level static and dynamic tests, without and with converter protection, protection sweep, averaged-model cross-check |
| `make_figures.py` | Draws every figure of the paper into `figures/` |
| `make_tables.py` | Writes the numbers of every results table into `tables/` |
| `data_rev/` | Raw per-run results and summaries (CSV) |

## Run
```
pip install -r requirements.txt
python run_revision.py      # A-E   (about 25 min on one core)
python run_revision2.py     # A2, D2, E2, C5, G (about 5 min)
python run_switching.py     # switching-level tests (about 1 min; needs gcc)
python make_tables.py
python make_figures.py
```

## Seeds
Random patterns: seed `1000+n` (experiment A, n = string size), `2008` (B), `3008` (C1), `4000+n` (C2), `5000+n` (C3), `11/22/33` (C4), `6000+k` (D), `7008` (C5), `8008` (G). Measurement noise: seed = trial index (A, B, C, D, G), `10000+trial` (C5), `7` (E), `3` (switching-level). PSO/GWO/DE: seed = trial index.

## Main parameters
PV module KC200GT: Ns = 54, Isc = 8.21 A, Voc = 32.9 V, Rs = 0.221 Ω, Rp = 415.4 Ω, a = 1.3, KV = −0.123 V/K, KI = 3.2 mA/K. Bypass diode: Schottky (Isd = 10 µA, n = 1) or pn (1 nA, n = 1.5), Rsd = 20 mΩ.

Converter: L = 2 mH, RL = 50 mΩ, C = 470 µF, Ron = 30 mΩ, VD = 0.7 V, Cdc = 1 mF, 200 V source through 0.5 Ω, fsw = 20 kHz, voltage loop 150 Hz, current loop 1 kHz, duty 0–0.95, MPPT period 10 ms. Protection (paper default): slew-rate limit 10 V/ms, current-reference limit 12 A, cycle-by-cycle limit 14 A.

BS-AP&O defaults: `wmin_frac=0.02`, `delta=0.01`, `max_search=40`, virtual end points at (0.076·Voc, 1.3·Isc·n_p) and (Voc, 0), error box `vr=ir=0.01` (per-measurement 2σ for 0.5 % noise; use `run_revision2.box(sigma, z_simultaneous(alpha, 80))` for a simultaneous (Bonferroni) certificate), settling hold 0.02·Voc for up to 2 periods, `M=0.5`, `dvmin_frac=0.002`, slope guard |ΔV| ≥ ΔVmin/2, optional slope filter `slope_beta` (default 0), change detector 10 %.

## Note on earlier versions
The first submission used a fixed-point solve of the bypass-diode equation that did not converge at high currents; it was replaced by a Newton solve and all results were regenerated. Simulation only: no DSP, hardware-in-the-loop or hardware results are included.
