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
| `src/error_analysis.py` | GBT errors on the test period by region, country and month, with a map |
| `src/horizons.py` | Persistence baseline and GBT for labels 1, 3 and 6 months ahead |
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

## Testing locally (no cluster, no S3)

```bash
pip install pyspark pandas pyarrow
cd src
python synthetic.py /tmp/acled-synth
SPARK_LOCAL=1 ACLED_DATA=/tmp/acled-synth ACLED_OUT=/tmp/acled-out python model.py
SPARK_LOCAL=1 ACLED_DATA=/tmp/acled-synth ACLED_OUT=/tmp/acled-out python error_analysis.py --quick
SPARK_LOCAL=1 ACLED_DATA=/tmp/acled-synth ACLED_OUT=/tmp/acled-out python horizons.py --quick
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

- No hyperparameter tuning yet.
- The spike definition (1 SD, 5-event floor) is one choice; others are untested.
- Country coverage expands over time (notably 2010, 2018 and 2020).
- The speed-up figure comes from one small job with three timed runs per setting.
