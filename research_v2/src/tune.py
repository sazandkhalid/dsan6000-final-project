"""Issues 7-10: grid search on the fixed 2022 validation year, class weights.

PySpark's TrainValidationSplit only splits at random, which would leak future
months, so the grid is run by hand on the time split, 3 fits at a time.
The test set is scored only for the configuration chosen on validation.
"""
import itertools, json, os, time
from concurrent.futures import ThreadPoolExecutor
from pyspark.sql import functions as F
import pandas as pd
from common import get_spark, save_json, OUT
from experiments_common import load_panel, fit_score, DEFAULTS
from metrics import average_precision, evaluate
import panel as P

grid = lambda **kw: [dict(zip(kw, v)) for v in itertools.product(*kw.values())]
GRIDS = {"lr": grid(regParam=[0.0001, 0.001, 0.01, 0.1], elasticNetParam=[0.0, 0.5, 1.0], maxIter=[100]),
         "rf": grid(numTrees=[100, 200], maxDepth=[6, 8, 10], seed=[6000]),
         "gbt": grid(maxDepth=[3, 5, 7], maxIter=[50, 100, 200], stepSize=[0.05, 0.1], seed=[6000])}

spark = get_spark("acled-tune")
df = load_panel(spark)
train, val, test = (df.filter(F.col("split") == s).cache() for s in ["train", "val", "test"])
chosen, start = {}, time.time()
done = pd.read_csv(f"{OUT}/tuning_grid.csv").to_dict("records") if os.path.exists(f"{OUT}/tuning_grid.csv") else []


def one(job):
    kind, params = job
    key = json.dumps(params)
    old = [r for r in done if r["model"] == kind and r["params"] == key]
    if old:                       # resume after an interrupted session
        return old[0]
    (v,), seconds, _ = fit_score(kind, params, P.BASE, train, [val])
    r = {"model": kind, "params": key, "fit_seconds": seconds,
         "val_pr_auc": average_precision(v.label.to_numpy(), v.score.to_numpy())}
    print(r, flush=True)
    done.append(r)
    pd.DataFrame(done).to_csv(f"{OUT}/tuning_grid.csv", index=False)
    return r


for kind in ["lr", "rf", "gbt"]:
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(one, [(kind, p) for p in GRIDS[kind]]))
    best = max(results, key=lambda r: r["val_pr_auc"])
    params = json.loads(best["params"])
    for tag, p, weight in [("default", DEFAULTS[kind], False), ("tuned", params, False),
                           ("tuned+weights", params, True)]:
        (v, t), seconds, _ = fit_score(kind, p, P.BASE, train, [val, test], weight=weight)
        chosen[f"{kind} {tag}"] = {"params": p, "fit_seconds": seconds, **evaluate(v, t)}
        print(kind, tag, chosen[f"{kind} {tag}"], flush=True)
        save_json(chosen, "tuned_models")
chosen["_grid_seconds"] = round(time.time() - start, 1)
save_json(chosen, "tuned_models")
spark.stop()
