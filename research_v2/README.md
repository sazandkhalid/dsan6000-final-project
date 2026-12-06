# research_v2: extra experiments (Mohammad's branch)

Scripts and results behind the slides that do not come from `main`'s own scripts:
text and neighbour features (slide 8), rolling backtests (slide 9), and the
1/2/3-worker scaling runs (slide 10). Everything here was run on the cluster on Nov 30, 2026,
before `main`'s `panel.py`, `evaluation.py` and `tune.py` were merged, so these scripts keep
their own copies of `common.py` and `panel.py` in `research_v2/src/`. They do not import from
`src/` and nothing in `src/` imports from here.

**Metric.** In `research_v2/results/v2/*.csv` the column `test_pr_auc` is *average precision*
(step function, computed with `metrics.py`, checked against a brute-force implementation).
It is not Spark's `areaUnderPR`. `results/cluster_run/` (from `main`'s code) has both
`test_pr_auc` (Spark) and `test_avg_precision`.

## Where each number comes from

| Slide | Result | File | Script |
|---|---|---|---|
| 8 | text only 0.212, base 0.353, base+text 0.345, base+neighbours 0.354 | `results/v2/feature_sets.csv` | `src/experiments.py` |
| 8 | paired bootstrap intervals over regions | `results/v2/bootstrap.csv` | `src/experiments.py` |
| 9 | backtests 2015 to 2025 | `results/v2/backtests.csv` | `src/experiments.py` |
| 10 | 1, 2, 3 workers (2 cores each) | `results/v2/scaling_{2,4,6}_r1.json` | `src/scaling.py <cores>` |
| 6 | horizons 1, 3, 6 months | `results/v2/horizons.csv` (slide 6 itself now uses `results/cluster_run/horizons.csv`) | `src/experiments.py` |
| n/a | tuning grid (72 fits) | `results/v2/tuning_grid.csv`, `tuned_models.json` | `src/tune.py` |
| n/a | LDA topics, region centroids, importances | `results/v2/` | `src/build_features.py` |

The scaling runs: `scaling_2_r1.json` is 1 worker (2 cores), `scaling_4_r1.json` is 2 workers,
`scaling_6_r1.json` is 3 workers. One run each (`r1`), so treat the timings as indicative.
`reports/screenshots/` has Spark UI pages from these runs (history server over the event logs).

## Running

On the master after `bash research_v2/cluster/start_cluster.sh`:

    bash research_v2/cluster/run_all.sh        # features, scaling 1/2/3 workers, tuning, experiments

`ACLED_WORK` (S3 prefix for checkpoints and saved features) and `ACLED_OUT` (output folder)
override the defaults in `src/common.py`. The default `ACLED_WORK` is one student bucket;
change it before running elsewhere.
