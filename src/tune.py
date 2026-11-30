"""Stage 3: hyperparameter tuning and class weights on the region-month panel.

Selection works like MLlib's TrainValidationSplit, but on the FIXED time split from panel.py:
every candidate is fitted on split == 'train' (target months to 2021) and compared on
split == 'val' (2022). No random folds and no CrossValidator: random folds would put future
months in the training side. TrainValidationSplit itself only takes a random trainRatio, so
the candidates are fitted from a thread pool instead (same idea as its `parallelism`).

Selection metric: average precision on validation (PR-AUC without Spark's linear
interpolation, see README "Things to know"). Test is only touched by the selected model of
each family, through evaluation.evaluate().

Class weights: weight = n_train / (2 * n_class), counted on train only, passed as weightCol.
Each family is tuned with and without weights; both best validation scores are reported.

Usage (from src/):
    python tune.py                       # all families, full grids, with and without weights
    python tune.py --models gbt          # one family: lr, rf, gbt (comma-separated)
    python tune.py --parallelism 2       # concurrent fits (default 4)
    python tune.py --weights none        # none | weighted | both (default both)
    python tune.py --quick               # tiny grid, to check that the code runs
Env equivalents: TUNE_MODELS, TUNE_PARALLELISM, TUNE_WEIGHTS, TUNE_QUICK=1.

Outputs in $ACLED_OUT: tuning_grid.csv (every grid point), tuning_best.csv (selected models
on test), tuning_run.json (settings and timings).
"""
import argparse, itertools, json, os, threading, time
from multiprocessing.pool import ThreadPool

import pandas as pd
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.functions import vector_to_array

import evaluation
from common import get_spark, OUT
from panel import build_panel, FEATURES
from evaluation import evaluate

SEED = 6000
FAMILIES = {   # key: (display name, estimator factory, full grid, quick grid)
    "lr": ("Logistic regression",
           lambda **p: LogisticRegression(maxIter=100, **p),
           dict(regParam=[0.0, 0.001, 0.01, 0.1], elasticNetParam=[0.0, 0.5, 1.0]),
           dict(regParam=[0.001, 0.1], elasticNetParam=[0.0])),
    "rf": ("Random forest",
           lambda **p: RandomForestClassifier(seed=SEED, **p),
           dict(numTrees=[100, 200], maxDepth=[6, 8, 10]),
           dict(numTrees=[10], maxDepth=[3, 5])),
    "gbt": ("Gradient-boosted trees",
            lambda **p: GBTClassifier(seed=SEED, **p),
            dict(maxDepth=[3, 5, 7], maxIter=[50, 100, 200], stepSize=[0.05, 0.1]),
            dict(maxDepth=[2, 3], maxIter=[5], stepSize=[0.1])),
}


def parse_args(argv=None):
    env = os.environ.get
    ap = argparse.ArgumentParser(description="Tune LR / RF / GBT on the fixed time split.")
    ap.add_argument("--models", default=env("TUNE_MODELS", "lr,rf,gbt"),
                    help="comma-separated families to tune: lr, rf, gbt (default all)")
    ap.add_argument("--parallelism", type=int, default=int(env("TUNE_PARALLELISM", "4")),
                    help="number of candidates fitted at the same time (default 4)")
    ap.add_argument("--weights", choices=["both", "none", "weighted"],
                    default=env("TUNE_WEIGHTS", "both"),
                    help="tune without class weights, with them, or both (default both)")
    ap.add_argument("--quick", action="store_true", default=env("TUNE_QUICK") == "1",
                    help="tiny grid for a smoke test")
    args = ap.parse_args(argv)
    args.models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    bad = [m for m in args.models if m not in FAMILIES]
    if bad or not args.models:
        ap.error(f"--models must be drawn from {sorted(FAMILIES)}, got {bad or 'nothing'}")
    if args.parallelism < 1:
        ap.error("--parallelism must be at least 1")
    return args


def expand(grid):
    """{'a': [1, 2], 'b': [3]} -> [{'a': 1, 'b': 3}, {'a': 2, 'b': 3}]"""
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def average_precision(df):
    """Average precision of `score` for `label` (tied scores count as one threshold).

    Uses evaluation.average_precision if that module provides one, so the metric stays in
    step with the rest of the project; otherwise computes it here.
    """
    shared = getattr(evaluation, "average_precision", None)
    if shared is not None:
        return float(shared(df))
    g = (df.groupBy("score").agg(F.sum("label").alias("pos"), F.count("*").alias("n"))
           .toPandas().sort_values("score", ascending=False))
    total = g.pos.sum()
    if total == 0:
        return 0.0
    precision = g.pos.cumsum() / g.n.cumsum()
    return float((g.pos / total * precision).sum())


def score(model, df):
    return model.transform(df).select("label", vector_to_array("probability")[1].alias("score"))


def class_weights(train):
    """Inverse class frequency on train only: n / (2 * n_class). Returns {label: weight}."""
    counts = {float(r["label"]): r["count"] for r in train.groupBy("label").count().collect()}
    n = sum(counts.values())
    return {label: n / (len(counts) * c) for label, c in counts.items()}


def tune_family(key, parts, args, on_result):
    """Fit every grid point of one family; return (rows, best) where best maps
    weighted (bool) -> dict(row=..., model=...) for the top validation score."""
    name, make, full, quick = FAMILIES[key]
    use_weights = {"both": [False, True], "none": [False], "weighted": [True]}[args.weights]
    jobs = [(i, params, w) for i, (w, params) in enumerate(
        itertools.product(use_weights, expand(quick if args.quick else full)))]
    lock, rows, best = threading.Lock(), [], {}

    def run(job):
        i, params, weighted = job
        est = make(**params)
        if weighted:
            est = est.setWeightCol("weight")
        t = time.time()
        model = est.fit(parts["train"])
        fit_s = round(time.time() - t, 1)
        val_ap = average_precision(score(model, parts["val"]))
        row = dict(model=name, params=json.dumps(params, sort_keys=True), weighted=weighted,
                   val_pr_auc=val_ap, fit_seconds=fit_s)
        with lock:
            rows.append((i, row))
            # ties go to the earlier grid point, so the choice does not depend on thread timing
            cur = best.get(weighted)
            if cur is None or (val_ap, -i) > (cur["row"]["val_pr_auc"], -cur["i"]):
                best[weighted] = dict(i=i, row=row, model=model)
            print(f"[{name}] {len(rows)}/{len(jobs)} {row}", flush=True)
            on_result(row)

    with ThreadPool(min(args.parallelism, len(jobs))) as pool:
        pool.map(run, jobs, chunksize=1)
    return [r for _, r in sorted(rows, key=lambda x: x[0])], best


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    spark = get_spark("acled-tune")

    panel = build_panel(spark)
    train_only = panel.filter(F.col("split") == "train")
    weights = class_weights(train_only)
    weight_col = F.lit(1.0)
    for label, w in weights.items():
        weight_col = F.when(F.col("label") == label, F.lit(w)).otherwise(weight_col)
    print("class weights (from train):", weights, flush=True)

    # Assemble and scale once (scaler fitted on train only, as in model.py), then cache, so
    # each candidate only pays for its own fit.
    asm = VectorAssembler(inputCols=FEATURES, outputCol="raw_features")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True)
    assembled = asm.transform(panel.withColumn("weight", weight_col)).select(
        "split", "label", "weight", "raw_features")
    scaler_model = scaler.fit(assembled.filter(F.col("split") == "train"))
    data = scaler_model.transform(assembled).select(
        "split", "label", "weight", "features").repartition(8).cache()
    sizes = {r["split"]: r["count"] for r in data.groupBy("split").count().collect()}
    parts = {s: data.filter(F.col("split") == s) for s in ["train", "val", "test"]}
    prep_s = round(time.time() - t_start, 1)
    print(f"panel ready in {prep_s}s, rows per split: {sizes}", flush=True)

    grid_path, best_path = f"{OUT}/tuning_grid.csv", f"{OUT}/tuning_best.csv"
    grid_rows, best_rows, family_s = [], [], {}

    def save_grid(row):   # rewritten after every fit, so a crash keeps what finished
        grid_rows.append(row)
        pd.DataFrame(grid_rows).to_csv(grid_path, index=False)

    for key in args.models:
        t = time.time()
        _, best = tune_family(key, parts, args, save_grid)
        family_s[key] = round(time.time() - t, 1)
        weighted = max(best, key=lambda w: (best[w]["row"]["val_pr_auc"], not w))
        chosen = best[weighted]
        res = evaluate(chosen["row"]["model"], score(chosen["model"], parts["val"]),
                       score(chosen["model"], parts["test"]), chosen["row"]["fit_seconds"])
        res.update(
            params=chosen["row"]["params"], weighted=weighted,
            val_avg_precision=chosen["row"]["val_pr_auc"],
            best_val_unweighted=best[False]["row"]["val_pr_auc"] if False in best else None,
            best_val_weighted=best[True]["row"]["val_pr_auc"] if True in best else None,
            best_params_unweighted=best[False]["row"]["params"] if False in best else None,
            best_params_weighted=best[True]["row"]["params"] if True in best else None)
        best_rows.append(res)
        pd.DataFrame(best_rows).to_csv(best_path, index=False)

    # grid file in a stable order (threads finish in any order)
    order = {FAMILIES[k][0]: n for n, k in enumerate(args.models)}
    grid = pd.DataFrame(grid_rows)
    grid = (grid.assign(_o=grid.model.map(order))
                .sort_values(["_o", "weighted", "val_pr_auc"], ascending=[True, True, False])
                .drop(columns="_o"))
    grid.to_csv(grid_path, index=False)

    run = dict(models=args.models, parallelism=args.parallelism, weights=args.weights,
               quick=args.quick, selection_metric="average precision on validation (2022)",
               class_weights={str(k): v for k, v in weights.items()}, rows_per_split=sizes,
               candidates=len(grid_rows), prep_seconds=prep_s, family_seconds=family_s,
               total_seconds=round(time.time() - t_start, 1))
    json.dump(run, open(f"{OUT}/tuning_run.json", "w"), indent=2)
    print(json.dumps(run, indent=2))
    print(pd.DataFrame(best_rows)[["model", "params", "weighted", "best_val_unweighted",
                                   "best_val_weighted", "test_pr_auc", "f1"]].to_string())
    spark.stop()


if __name__ == "__main__":
    main()
