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
| `src/evaluation.py` | PR-AUC, ROC-AUC, validation threshold, precision/recall/F1 |
| `src/model.py` | Baselines and MLlib models on the panel |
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
SPARK_LOCAL=1 ACLED_DATA=/tmp/acled-synth ACLED_OUT=/tmp/acled-out python tune.py --quick
```

`SPARK_LOCAL=1` runs Spark in `local[*]` mode, `ACLED_DATA` points at the data and
`ACLED_OUT` keeps test outputs out of `results/`. Synthetic numbers mean nothing:
this only checks that code runs.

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
| Threshold | best validation F1 | `model.py` lines 97-102 |
| Baselines | spike persists; violent / (threshold + 1) | `model.py` lines 110-116 |
| Models | logistic regression, random forest, gradient-boosted trees | `model.py` lines 118-135 |

## Things to know when reading the outputs

- **Persistence baseline PR-AUC.** `model_metrics.csv` shows 0.270, which comes
  from Spark's linear interpolation of the precision-recall curve. For a yes/no
  score, average precision is 0.172. `make_reports.py` (lines 130-135) applies
  this correction, and the Spark report shows 0.172.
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
