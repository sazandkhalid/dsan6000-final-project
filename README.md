# Forecasting Conflict Escalation with ACLED (DSAN 6000)

Mohammad Yassin and Sazan Khalid

**Question:** can recent event history predict a spike in violent events in a
sub-national (admin1) region over the next month?

## Layout

| Path | Contents |
|---|---|
| `src/common.py` | Spark session settings, data loading, cleaning |
| `src/inspect_data.py` | Schema check of the two S3 copies (local mode) |
| `src/eda.py` | EDA stage: distributions and data quality |
| `src/panel.py` | Region-month panel, features, label and time split |
| `src/evaluation.py` | PR-AUC, average precision, ROC-AUC, validation threshold, precision/recall/F1 |
| `src/tracking.py` | Optional MLflow logging of each model's params, metrics and fit time |
| `src/model.py` | Baselines and MLlib models on the panel |
| `src/experiments.py` | Calm vs already-violent results, momentum vs process feature sets |
| `src/error_analysis.py` | GBT errors on the test period by region, country and month, with a map |
| `src/horizons.py` | Persistence baseline and GBT for labels 1, 3 and 6 months ahead |
| `src/tune.py` | Hyperparameter grids and class weights, selected on the 2022 validation year |
| `src/synthetic.py` | Small fake ACLED-shaped dataset for local testing |
| `src/scaling.py` | Timing with 2 and 4 executor cores |
| `src/verify_pandas.py` | Recomputes data counts and the persistence baseline without Spark |
| `src/make_reports.py` | Builds the two PDF reports from the saved outputs |
| `cluster/` | Scripts that start the master and two EC2 workers |
| `results/` | Outputs used in the reports (second model run) |
| `results_run1/` | Outputs of the first model run |
| `logs/` | Run logs and the pandas check (`verify.log`) |
| `reports/` | EDA and Spark progress reports |

## Setup

- Data: `s3://dsan6000-data/acled-events/` (Parquet partitioned by year, about 0.44 GB)
- Spark 4.3.0 standalone cluster: master and driver on one t2.large, two t2.large
  workers, each with a 2-core, 5 GB executor
- S3 access through `hadoop-aws` 3.5.0 and the EC2 instance role (no keys in code)
- Python: PySpark, pandas. The check script also needs numpy and pyarrow; the
  report script needs matplotlib and reportlab

## Running it

On the master instance, with Spark unpacked at `~/spark-4.3.0-bin-hadoop3`:

```bash
bash cluster/start_cluster.sh      # starts the master, launches 2 workers
cd src
python eda.py
python model.py
python experiments.py
python tune.py                     # optional: tuning, see "Tuning" below
python scaling.py 2
python scaling.py 4
python verify_pandas.py > ../logs/verify.log
python make_reports.py
```

`make_reports.py` also reads `results/master_status.json` (a saved copy of the
Spark master's status JSON, port 8080, path `/json/`) and `results_run1/`. No
script creates either one.

The workers shut themselves down after 3 hours, which terminates them. Their IDs
are written to `cluster/worker_ids.txt`. Stop the master instance by hand.

## Error analysis and longer horizons

Both scripts fit the GBT with the `model.py` settings and write to `results/` (or
`ACLED_OUT`). Run them from `src/` on the master, after `start_cluster.sh`:

```bash
python error_analysis.py     # where the GBT alerts go wrong
python horizons.py           # label 1, 3 and 6 months ahead
```

Add `--quick` to either one for a test run with 10 trees instead of 50.

`error_analysis.py` takes the threshold that `evaluate()` picks on validation and marks
every test row as hit, false alarm, missed spike or true negative.

| Output | Contents |
|---|---|
| `errors_by_region.csv` | One row per (country, admin1), most errors first, with the average event latitude/longitude |
| `errors_by_country.csv` | The same counts per country |
| `errors_by_month.csv` | The same counts per target month |
| `errors_by_history.csv` | Calm regions against already violent ones |
| `errors_metrics.csv` | Threshold and scores of this fit |
| `errors_map.png` | False alarms and missed spikes per region |

A row is "calm" when the region had no spike month in the 12 months up to the feature
month, and "violent" otherwise. The region, country and month tables split false alarms
and missed spikes the same way (`false_alarms_calm`, `missed_spikes_violent`, ...).
Precision is blank where a group had no alerts, recall where it had no spikes.

`horizons.py` writes `horizons.csv` (one row per horizon and model) and
`horizons_pr_auc.png`. Other options: `--horizons 1 2 3` and `--purge`.

- Before fitting, it checks for each horizon that the target month is the feature month
  plus h, that no training target month falls in the validation or test period, and that
  the label is the count in the target month. It stops if a check fails.
- For h > 1, the first h-1 target months of validation and of test have a feature month
  before the previous period ended. No label is shared, but the model has seen labels
  from months after those rows' feature month. `--purge` drops those rows.
- `test_pr_auc` is Spark's value. For the yes/no persistence baseline it is too high (see
  below), so `test_avg_precision` holds the corrected value and the plot uses it.
- The spike threshold is always mean + 1 SD of months t-11..t, also for h = 3 and 6.

## Tuning

`tune.py` fits every grid point on the training months (target month to 2021) and
picks the one with the best average precision on the 2022 validation year. It never
uses random folds or `CrossValidator`, which would train on months that come after
the ones being scored. MLlib's `TrainValidationSplit` only offers a random split, so
the script fits the candidates from a thread pool instead (`--parallelism`, default
4, the same idea as `TrainValidationSplit(parallelism=4)`).

| Family | Grid | Points |
|---|---|---|
| Logistic regression | `regParam` {0, 0.001, 0.01, 0.1} x `elasticNetParam` {0, 0.5, 1} | 12 |
| Random forest | `numTrees` {100, 200} x `maxDepth` {6, 8, 10} | 6 |
| Gradient-boosted trees | `maxDepth` {3, 5, 7} x `maxIter` {50, 100, 200} x `stepSize` {0.05, 0.1} | 18 |

Each grid runs twice: without class weights and with a `weightCol` of
inverse-class-frequency weights, `n / (2 * n_class)`, counted on train only. That is
72 fits in total. Only the selected model of each family is scored on test.

```bash
cd src
python tune.py                           # everything
python tune.py --models gbt              # one family: lr, rf, gbt (comma-separated)
python tune.py --weights none            # none | weighted | both
python tune.py --parallelism 2
python tune.py --quick                   # tiny grid, checks that the code runs
```

`TUNE_MODELS`, `TUNE_PARALLELISM`, `TUNE_WEIGHTS` and `TUNE_QUICK=1` do the same as
the flags. Outputs go to `results/` (or `$ACLED_OUT`):

- `tuning_grid.csv`: one row per fit (model, params, weighted, validation average
  precision in `val_pr_auc`, fit seconds). It is rewritten after every fit, so an
  interrupted run keeps what finished.
- `tuning_best.csv`: the selected model of each family with the `evaluate()` test
  metrics, plus the best validation score with and without weights.
- `tuning_run.json`: settings, class weights and timings.

Fit seconds are wall-clock times while other candidates were fitting, so they are
not comparable with the single-fit times in `model_metrics.csv`. The workers shut
down 3 hours after launch: start the cluster fresh before a full run, or run one
family at a time.

## Testing locally (no cluster, no S3)

```bash
pip install pyspark pandas pyarrow
cd src
python synthetic.py /tmp/acled-synth
SPARK_LOCAL=1 ACLED_DATA=/tmp/acled-synth ACLED_OUT=/tmp/acled-out python model.py
SPARK_LOCAL=1 ACLED_DATA=/tmp/acled-synth ACLED_OUT=/tmp/acled-out python error_analysis.py --quick
SPARK_LOCAL=1 ACLED_DATA=/tmp/acled-synth ACLED_OUT=/tmp/acled-out python horizons.py --quick
SPARK_LOCAL=1 ACLED_DATA=/tmp/acled-synth ACLED_OUT=/tmp/acled-out python tune.py --quick
SPARK_LOCAL=1 ACLED_DATA=/tmp/acled-synth ACLED_OUT=/tmp/acled-out python experiments.py --quick
```

`SPARK_LOCAL=1` runs Spark in `local[*]` mode, `ACLED_DATA` points at the data and
`ACLED_OUT` keeps test outputs out of `results/`. Synthetic numbers mean nothing:
this only checks that code runs.

## Tracking runs with MLflow (optional)

```bash
pip install mlflow
cd src
python model.py                                             # logs one MLflow run per model
cd .. && mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # browse at http://127.0.0.1:5000
```

`model.py` calls `tracking.log_run` after each model. Each MLflow run holds the model's
settings (hyperparameters, split dates, row counts), every number from `evaluate()`
including `fit_seconds`, and the Spark master and application ID as tags.

- Without `mlflow` installed, or with `MLFLOW_DISABLE=1`, nothing is logged and the
  pipeline runs as before. A tracking error prints a `[tracking]` warning and the run goes on.
- Runs go to a SQLite file, `mlruns/mlflow.db` (git-ignored). Set `MLFLOW_TRACKING_URI` to
  use another store or a tracking server, and `MLFLOW_EXPERIMENT_NAME` to change the
  experiment (default `acled-escalation`).
- Local test runs are logged too. Use `MLFLOW_DISABLE=1` or a separate
  `MLFLOW_EXPERIMENT_NAME` to keep synthetic numbers apart from real ones.

## Experiments (`src/experiments.py`)

```bash
cd src
python experiments.py            # on the cluster, after start_cluster.sh
SPARK_LOCAL=1 ACLED_DATA=/tmp/acled-synth ACLED_OUT=/tmp/out-exp python experiments.py --quick
```

`--quick` uses small models (5 boosting rounds, 10 trees, 10 LR iterations) and is only
for checking that the code runs. The script does not change `model.py`'s outputs.

**1. Calm vs already-violent regions.** Most of the model's signal is momentum: violence
that is already high tends to stay high. The harder and more useful case is a spike in a
region that has been calm (the "hard problem" of Mueller and Rauh). Each row gets a calm
flag from months up to t only, and every model is scored on the two groups separately.

| Definition | A row is calm when |
|---|---|
| `no_spike_12m` (main) | no month in t-11..t was a spike (same spike rule as the label) |
| `no_spike_6m` (looser) | no month in t-5..t was a spike |
| `low_violence_12m` | fewer than 12 violent events in t-11..t (under one a month) |

All rows not calm are "violent". Models: the two baselines, logistic regression, random
forest and GBT with `model.py`'s features and settings. The decision threshold is the one
chosen on the whole validation set, so precision, recall and F1 for a group show how the
model as deployed does on those rows.

**2. Momentum vs process feature sets.** Is anything learned beyond past violence (the
Blair and Sambanis debate)? Logistic regression and GBT are trained on each set:

| Set | Features |
|---|---|
| `momentum` (14) | violent now, lag 1-2, 3- and 12-month mean, 12-month SD, battles, explosions, violence against civilians, fatalities (now and 3-month), ratio, spike-now flag |
| `process` (30) | protests, riots, strategic developments, total events, actors, civilian targeting, rest-of-country violence: now and lagged 1, 2, 3 months; 12-month mean of total events |
| `process_narrow` (13) | protests, riots, strategic developments only: now and lagged 1, 2, 3 months |
| `both` (43) | momentum + process (contains all 22 `model.py` features) |

Counts include month of year, which is in every set. Event counts are log1p-transformed.
`process` follows the wider list, but total events, actors, civilian targeting and
rest-of-country violence all include or reflect violent events, so it is not free of
momentum. `process_narrow` is the cleaner test.

| Output | Contents |
|---|---|
| `calm_split_counts.csv` | rows, spikes and spike rate per definition, split and group |
| `calm_split_metrics.csv` | one row per model, definition and group (plus `all`) |
| `feature_set_metrics.csv` | the same, per feature set and model |
| `feature_set_importance.csv` | GBT importances and LR coefficients per feature set, with momentum/process group |
| `experiments_run.json` | definitions, feature lists, timing |

Reading the metrics:

- PR-AUC depends on the spike rate, which differs between groups. Compare
  `pr_auc_over_rate` (PR-AUC divided by the group's spike rate; 1 means no better than
  chance) across groups, not raw PR-AUC.
- Under the two `no_spike` definitions the spike-now flag is 0 for every calm row, so
  "spike persists" cannot rank calm rows at all: ROC-AUC 0.5, PR-AUC equal to the spike
  rate, recall 0. That is by construction; the question is how much the other models keep.
- PR-AUC and ROC-AUC are blank for a group with no spikes or only spikes.

## Method

| Step | Choice | Where |
|---|---|---|
| Violent event | Battles, Explosions/Remote violence, Violence against civilians | `common.py` line 6 |
| Unit | country, admin1, calendar month | `model.py` lines 22-30 |
| Zero-fill | every month from the country's first record to Aug 2025 | `model.py` lines 32-37 |
| Window features | lags, 3- and 12-month statistics, rest-of-country violence | `model.py` lines 39-57 |
| Rows kept | at least 13 months of history and violence in the past 12 | `model.py` line 60 |
| Label | next month above 12-month mean + 1 SD, and at least 5 events | `model.py` lines 61-62 |
| Features | 19 log-transformed counts, ratio, spike-now flag, month (22) | `model.py` lines 64-69 |
| Split by target month | train to 2021, validate 2022, test Jan 2023 to Aug 2025 | `model.py` lines 71-73 |
| Threshold | best validation F1 over the 50th-99th score percentiles, one Spark aggregation | `evaluation.py`, `best_threshold` |
| Baselines | spike persists; violent / (threshold + 1) | `model.py` lines 110-116 |
| Models | logistic regression, random forest, gradient-boosted trees | `model.py` lines 118-135 |

## Things to know when reading the outputs

- **Persistence baseline PR-AUC.** `model_metrics.csv` shows 0.270, which comes
  from Spark's linear interpolation of the precision-recall curve. For a yes/no
  score, average precision is 0.172. `make_reports.py` (lines 130-135) applies
  this correction, and the Spark report shows 0.172. New runs of `model.py` also write
  `val_avg_precision` and `test_avg_precision` (average precision computed in Spark for
  every model, `evaluation.py`, `avg_precision`). The files in `results/` predate these
  columns, and `make_reports.py` still uses its own correction.
- **`spark.locality.wait`.** The EDA run, the first model run and the scaling runs
  used 3s. The second model run used 0s, which is now the default in
  `common.py`. Set `LOCALITY_WAIT=3s` to use the earlier value.
- **What was checked without Spark.** Data counts, panel size, spike rates and the
  persistence baseline. Model scores, feature importances and timings come only
  from the Spark runs.
- **Hard-coded report text.** `make_reports.py` has some values typed into the
  text, such as the report date and the 8 rows missing admin1.

## Limitations

- Tuning (`tune.py`) has only been run on synthetic data so far; the reported model
  scores still use the untuned settings in `model.py`.
- The spike definition (1 SD, 5-event floor) is one choice; others are untested.
- Country coverage expands over time (notably 2010, 2018 and 2020).
- The speed-up figure comes from one small job with three timed runs per setting.
