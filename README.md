# SusPull: Layer-Aware Sustained Pull

Simulation code and aggregated results for SusPull, a scheme in which a roadside unit (RSU) pulls the server-made layers of the local dynamic map (LDM) on behalf of the vehicles that will enter its range. For every topic on the reported route of a vehicle, which is one LDM layer of one directed road segment, the RSU keeps a valid copy by repeating a pull request before the copy expires. Sustaining starts one backhaul round trip before the lower quantile (level epsilon) of the predicted arrival time and ends at the upper quantile (level 1 - epsilon). The scheme has no subscription and no per-topic decision step.

This repository previously held an earlier version of the scheme under the name LAPS (Layer-Aware Proxy Subscription). That version remains in the code as the variants SusPull-sel and SusPull-sel-sub, and the earlier files are in the Git history.

## Names in the code and in the paper

| Method key (code, CSV column `code_name`) | Name in the paper | Role |
|---|---|---|
| `PullKeepE` | SusPull | Proposed scheme, quantile level fixed at epsilon |
| `PullKeepEMean` | SusPull-mean | Ablation: sustaining starts at the mean predicted arrival |
| `ProposedDK` | SusPull-sel | Ablation: only topics judged to need it are sustained |
| `ProposedD` | SusPull-sel-sub | Ablation: SusPull-sel with a subscription as the means |
| `ProposedDKMean`, `ProposedDKHold` | SusPull-sel-mean, SusPull-sel-hold | Further variants of SusPull-sel |
| `PullKeepQ`, `PullQ`, `EarlySubQ` | same | Baselines whose level is tuned for each environment (TPE, Optuna) |
| `PullOnly`, `EarlySub`, `Oracle`, `StatBound`, `RSUC`, `ReA` | same | Baselines |

The aggregated CSV files use the names of the paper in the column `method`.

## Repository layout

| Path | Content |
|---|---|
| `config.md` | All simulation parameters (layers, network, mobility, targets). `code/config.py` reads the `key \| value` rows of its tables. Comments are in Korean. |
| `code/engine.py`, `code/net/`, `code/ldm/` | Event-driven simulator: RSUs, backhaul, vehicles, LDM layer publication. |
| `code/mobility/` | Zone entry and exit extraction from SUMO trajectories, arrival prediction and its error distribution. |
| `code/policy/proposed.py` | SusPull and its variants, and the tuned baselines. |
| `code/policy/baselines.py` | PullOnly, EarlySub, Oracle, RSUC, ReA, StatBound. |
| `code/policy/analysis.py` | Byte model of subscription and pull, used by the SusPull-sel variants. |
| `code/metrics.py` | Late first receipt, violation time ratio, first receipt delay, backhaul bytes. |
| `code/run.py` | Experiment driver (extraction, predictor fitting, tuning of baselines, runs). Resumable: finished units are skipped. |
| `code/figures/plot_figs_v5.py` | Draws the result figures from `data/summary/`. Names, colors, and order come from `visualizer/config.md`. |
| `etc/scripts/summarize_v5.py`, `etc/scripts/viol_v5.py` | Aggregate the per-run results into `data/summary/v5_*.csv`. |
| `code/tests/` | Unit tests (`pytest`). Tests that need generated data are skipped when the data is absent. |
| `data/summary/` | Aggregated results behind the tables and figures of the paper. |

`data/summary/v5_summary.csv` holds one row per scheme, target, and variation, pooled over 98 environments and 5 evaluation seeds. `v5_pairs_vs_laps.csv` holds the paired backhaul differences against SusPull with bootstrap intervals (the file name is historical). `v5_by_env.csv` holds one row per environment, and `v5_viol.csv` the violation time ratio and the first receipt delay.

## Real road network (LuST)

The supplementary experiment on a real road network uses the Luxembourg SUMO Traffic (LuST) scenario (L. Codeca et al., IEEE Intell. Transp. Syst. Mag., 2017; https://github.com/lcodeca/LuSTScenario, MIT license, commit 5edb7ec), which is not included here. Set the environment variable `LUST_DIR` to its `scenario` directory. The scripts in `code/tools/real_road/` cut a 3 x 3 km window of the city center with 18 RSUs at signalized intersections, record 08:00 to 09:00 with SUMO 1.26.0 at two demand levels, and run the same schemes and tuning as on the grid (`build_lust.py`, `run_lust.py`, then `etc/scripts/summarize_lust.py`). The RSU layout is in `data/summary/lust_rsu_layout.json`, and the aggregated results are in `data/summary/lust_summary.csv`, `lust_pairs.csv`, and `lust_calib.csv`. LuST was validated with SUMO 0.26, so the mobility produced with newer versions is not validated.

## Additional experiments

The following runs extend the main experiments, and their aggregates are the files `data/summary/r4_*.csv`, `lust_summary_r4.csv`, and `lust_pairs_r4.csv`.

| Method key | Name in the paper | Role |
|---|---|---|
| `OraclePull` | Oracle-pull | Near-zero late pull reference that knows the actual arrival times and the realized backhaul delays |
| `PullKeepEHalf`, `PullKeepEMeanHalf` | SusPull and SusPull-mean at the level epsilon/2 | Guaranteed-target variants |

- Quantile levels epsilon/2: `run.py --methods PullKeepEHalf,OraclePull` with the usual epsilon list. `r4_grid_axis.csv` maps each target epsilon to the level used.
- Stochastic backhaul delay: `run.py --bh-dist exp` or `--bh-dist sgamma` with `--bh-base` and `--bh-shape` (a fixed base plus an exponential or gamma tail with the configured mean). Summaries are `r4_bh_*.csv` and, after the oracle request rule was finalized, `r4_bh2_*.csv`.
- LuST with evaluation seeds 11 to 20: `etc/scripts/summarize_lust.py --r4` writes `lust_summary_r4.csv` and `lust_pairs_r4.csv` with per-seed 95% intervals.
- Assumption and cause checks: `etc/scripts/r4_a2_gap.py`, `r4_oracle_late_vehicles.py`, `r4_exempt_check.py`, and `r4_rsuc_check.py`. The bootstrap interval against Oracle-pull is from `r4_boot_oraclepull.py`.

Set `LAYEREDAOI_FIRST_DUMP=1` to also store every late first receipt of a run (`first_late.npz`). Existing result columns do not change.

## Requirements

Python 3.11 or later and [uv](https://docs.astral.sh/uv/). Install the dependencies with

```
uv sync
```

## Reproducing the figures from the aggregated results

```
uv run python code/figures/plot_figs_v5.py
```

The figures are written to `visualizer/`. This step uses only `data/summary/*.csv`.

## Running the simulations

1. Vehicle trajectories. The experiments use SUMO trajectories of a 9 x 9 grid of signalized intersections with 500 m spacing and two lanes per road, Krauss car-following with driver imperfection 0.5, 14 traffic densities from 2.5 to 50 vehicles per lane-kilometer, and 7 speed limits from 10 to 70 km/h (98 environments). Five seeds are used for fitting and five other seeds for evaluation. The trajectories are not included because of their size. Set `mobility.root` in `config.md` to the directory that holds them.
2. Main runs for layers 3 and 2, all targets epsilon. The output directories are set with the environment variables `LAYEREDAOI_RUNS` and `LAYEREDAOI_CALIB`.
   ```
   uv run python code/run.py --scope l32 --phase base --workers 8
   uv run python code/run.py --scope l32 --phase base --methods PullKeepE,PullKeepEMean,ProposedDK,ProposedD,PullKeepQ,PullQ,EarlySubQ
   ```
3. Sensitivity runs use `--dbh`, `--dbh-assumed`, `--radio-rate`, `--fit-shift`, `--report-rate`, and `--phase sens --amax-ratios`. See `uv run python code/run.py --help`.
4. Aggregation and figures:
   ```
   uv run python etc/scripts/summarize_v5.py
   uv run python etc/scripts/viol_v5.py
   uv run python code/figures/plot_figs_v5.py
   ```

## Tests

```
cd code
uv run python -m pytest -q
```
