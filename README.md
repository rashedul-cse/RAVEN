# RAVEN: joint integrity verification and repair scheduling for vehicular edge networks

Code, run scripts, seeds and per-round results for the manuscript *Before the Next Contact: Joint Integrity Verification and Network-Constrained Repair Scheduling in Intermittently Connected Vehicular Edge Networks* (submitted to *Ad Hoc Networks*).

Every number in the paper's evaluation can be recomputed from the per-round CSV files in `.cache/` without rerunning a simulation. The simulations themselves can also be rerun with the scripts and seeds below.

## Quick start

```sh
git clone https://github.com/<your-account>/raven-edge-repair.git
cd raven-edge-repair
pip install -r requirements.txt
export CS_WORKDIR="$PWD" PYTHONPATH="$PWD/code"
python code/complementary_example.py   # 0.8, 0.8, 0.8, 0.825
```

## Layout

| Path | Contents |
|---|---|
| `code/raven4.py`, `code/raven4_eval.py` | Simulator v4 (explicit per-message simulation, effective audit depth `min(d, n_i)`, decision delay) and policy evaluation |
| `code/raven3.py`, `code/raven3_eval.py`, `code/raven2*.py` | Earlier simulator versions, still used for the v3 settings listed below |
| `code/runner3.py`, `code/runner4.py` | Round loops; write `.cache/v3/` and `.cache/v4/` |
| `code/lust.py`, `code/lust4.py`, `code/lust_extract.py` | Luxembourg SUMO Traffic (LuST) environment and trace extraction |
| `code/exact_validation.py`, `code/exact_multi.py`, `code/hybrid_valid.py`, `code/theory_checks.py` | Exact small-instance checks |
| `code/analysis3.py`, `code/analysis4.py` | Pooled ratios, paired bootstrap, sign-flip test, Holm adjustment, cluster bootstrap |
| `code/final_numbers4.py`, `code/holm_table.py`, `code/budget_analysis.py` | Summary numbers, multiple-testing table, budget sweep |
| `code/fig_budget.py`, `code/fig_forest4.py`, `code/figs3.py` | Figures |
| `code/complementary_example.py` | Exact check of the complementary-audits example (prints 0.8, 0.8, 0.8, 0.825) |
| `code/run_*.py` | The exact launch scripts and seeds used for every run |
| `.cache/v3/`, `.cache/v4/` | One CSV per chunk of rounds: every policy's outcome in every round (about 34 MB) |
| `results/` | Summary tables written by the analysis scripts |
| `sumo/run_lust.sh` | SUMO command that produced the LuST traces |
| `checks/check_r5_evidence.py`, `checks/check_r5_alerts.py` | Checks that staging uses the unconditional delivery estimate for unaudited replicas, conditions only on scheduled reports and audit responses, and infers nothing from a missing alert |

## Requirements

Python 3.13 with the packages in `requirements.txt`. The runs in the paper used NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5 and Matplotlib 3.11.2 on a two-core virtual machine. LuST runs also need SUMO 1.29 (`pip install eclipse-sumo sumolib`) and pyarrow.

## Recomputing the reported numbers (minutes)

```sh
export CS_WORKDIR="$PWD"           # the package root; code reads and writes .cache/ under it
export PYTHONPATH="$PWD/code"
cd results
python ../code/final_numbers4.py   # Fig. (forest) intervals, 50,000 paired bootstrap resamples -> results/v4/forest.csv
python ../code/holm_table.py       # sign-flip and bootstrap tests, Holm adjustment -> results/v4/holm_tests.csv
cd ..
python -c "import budget_analysis as B; print(B.summarise('budget_default')[0])"   # audit-budget sweep
python code/fig_budget.py           # needs results/v4/budget_sweep.csv; writes figures/fig_budget.png
python code/fig_forest4.py results/v4/forest.csv figures/fig_forest.png
```

## Rerunning the simulations (hours)

All policies in a round share the same true future and fault and detection draws, so comparisons are paired. Round `r` of a run uses seed `seed0 + 1000 r`.

| Script | Runs (tag: rounds, seed0) | Paper |
|---|---|---|
| `run_v3_settings.py` | default, loss, mismatch, eqw, corr, corr10 (200, 32000000 except default 300, 31000000); cap0--cap100, cap50corr (200, 33000000); W2000, W8000, rsu25, rsu100 (150, 34000000); N120 (100), N240 (60) | Forest rows marked version 3; capability sweep |
| `run_p1.py` | default (300, 31000000), unlimited, congested | Headline table, depth, contention |
| `run_p2.py` | loss (200), lust60/120/240 (200/100/60, 35000000) | Loss and LuST results |
| `run_p3.py` | exact multi-audit optimum, 150 instances | Table of gain ratios |
| `run_p4.py` | hybrid-index validation, 60 instances | Hybrid index paragraph |
| `run_p5.py` | tight (200) | Depth results, tight setting |
| `run_p6.py` | contended (150) | Contention table |
| `run_r4a.py` | budget_default (300, 31000000, B = 1,2,3,4,6,8,12); delay_default_2/5/10 (150, 31000000) | Budget sweep; decision timing |
| `run_r4b.py` | budget_lust60 (200, 35000000); contended_r4 (150, 38000000); delay_tight_2/5/10 (200, 37000000) | Budget sweep; effective-depth rerun; decision timing |

The `run_*.py` scripts add the `code/` folder to the import path themselves. Set `CS_WORKDIR` to the package root before running them.

## LuST traces (not included)

The raw floating-car data (1.3 GB) and the extracted box (`box.npz`, 190 MB) are not included because of their size. To regenerate them, clone the LuST scenario (Codecà et al., 2017; https://github.com/lcodeca/LuSTScenario), run `sumo/run_lust.sh` inside `LuSTScenario/scenario`, copy the outputs to `.cache/lust_out/` and the network to `.cache/lust/scenario/lust.net.xml`, and run `python code/lust_extract.py`. The study area is the 3 x 3 km box [4000, 3250, 7000, 6250] m with 16 RSUs at the traffic-light junctions in it.

## Notes

- `.cache/v4/contended_*` and `.cache/v4/contended_r4_*` are the contended setting before and after the effective-depth correction; every round's outcome is identical.
- `figs3.py` was written for a plotting-style helper library that is not included; it falls back to plain Matplotlib.
- Code is released under the MIT License (`LICENSE`); see `CITATION.cff` for how to cite.
