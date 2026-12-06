"""Issues 12, 13, 14, 16, 18, 19 on the saved panel.

Model: gradient-boosted trees with the parameters chosen on 2022 validation.
"""
import json
import numpy as np, pandas as pd
from pyspark.sql import functions as F
from common import get_spark, save_json, OUT
from experiments_common import load_panel, fit_score, TEXT, DEFAULTS
from metrics import evaluate, average_precision
import panel as P

with open(f"{OUT}/tuned_models.json") as f:
    GBT = json.load(f)["gbt tuned"]["params"]
SETS = {"base": P.BASE, "momentum": P.MOMENTUM, "process": P.PROCESS,
        "momentum+process": P.MOMENTUM + P.PROCESS, "base+text": P.BASE + TEXT,
        "base+neighbours": P.BASE + P.NEIGHBOUR, "base+text+neighbours": P.BASE + TEXT + P.NEIGHBOUR,
        "text only": TEXT}
GROUPS = {"all": lambda d: d, "calm": lambda d: d[d.calm == 1], "recent spike": lambda d: d[d.calm == 0]}

spark = get_spark("acled-experiments")
df = load_panel(spark)
train, val, test = (df.filter(F.col("split") == s).cache() for s in ["train", "val", "test"])

# ---- feature sets, calm vs already-violent (13, 14, 16) ----
rows, preds = [], {}
for name, feats in SETS.items():
    (v, t), seconds, model = fit_score("gbt", GBT, feats, train, [val, test])
    preds[name] = (v, t)
    for g, pick in GROUPS.items():   # threshold is chosen within each group's validation rows
        rows.append({"features": name, "group": g, "n_features": len(feats), "fit_seconds": seconds,
                     **evaluate(pick(v), pick(t))})
    pd.DataFrame(rows).to_csv(f"{OUT}/feature_sets.csv", index=False)
    if name == "base+text+neighbours":
        imp = sorted(zip(feats, model.stages[-1].featureImportances.toArray().tolist()), key=lambda x: -x[1])
        save_json(imp[:25], "importance_full")
    print(name, rows[-3]["test_pr_auc"], flush=True)

# persistence rule on the same groups
base_v, base_t = preds["base"]
for g, pick in GROUPS.items():
    v, t = (pick(d).assign(score=lambda d: d.is_spike_now) for d in (base_v, base_t))
    rows.append({"features": "rule: spike persists", "group": g, "n_features": 1, "fit_seconds": 0,
                 **evaluate(v, t)})
pd.DataFrame(rows).to_csv(f"{OUT}/feature_sets.csv", index=False)


def bootstrap(a, b, reps=1000):
    """Paired bootstrap over regions: uncertainty of a PR-AUC difference (b - a)."""
    key = ["country", "admin1", "month"]
    m = a[key + ["label", "score"]].merge(b[key + ["score"]], on=key, suffixes=("_a", "_b"), validate="1:1")
    groups = list(m.groupby(["country", "admin1"]).indices.values())
    y, sa, sb = m.label.to_numpy(), m.score_a.to_numpy(), m.score_b.to_numpy()
    rng, diffs = np.random.default_rng(6000), []
    for _ in range(reps):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(average_precision(y[idx], sb[idx]) - average_precision(y[idx], sa[idx]))
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {"diff": average_precision(y, sb) - average_precision(y, sa),
            "ci_low": float(lo), "ci_high": float(hi)}


boot = []
for other in ["base+text", "base+neighbours", "base+text+neighbours"]:
    for g, pick in GROUPS.items():
        boot.append({"compare": f"{other} minus base", "group": g,
                     **bootstrap(pick(preds["base"][1]), pick(preds[other][1]))})
        print(boot[-1], flush=True)
        pd.DataFrame(boot).to_csv(f"{OUT}/bootstrap.csv", index=False)

# ---- error analysis (18): base model, threshold from validation ----
thr = next(r["threshold"] for r in rows if r["features"] == "base" and r["group"] == "all")
t = preds["base"][1].assign(alert=lambda d: (d.score >= thr).astype(int))
t["tp"], t["fp"] = t.alert * t.label, t.alert * (1 - t.label)
t["fn"] = (1 - t.alert) * t.label
t.to_csv(f"{OUT}/test_predictions_base.csv", index=False)
for level, keys in [("region", ["country", "admin1"]), ("country", ["country"])]:
    t.groupby(keys)[["tp", "fp", "fn", "label"]].sum().reset_index().to_csv(
        f"{OUT}/errors_by_{level}.csv", index=False)

# ---- longer horizons (19): split by the month being predicted ----
horizons = []
for h in P.HORIZONS:
    d = (df.filter(F.col(f"label_{h}").isNotNull()).withColumn("hsplit", P.split_col(h))
         .withColumn("moy", F.month(f"target_{h}")))
    tr, va, te = (d.filter(F.col("hsplit") == s) for s in ["train", "val", "test"])
    (v, te_), _, _ = fit_score("gbt", GBT, P.BASE, tr, [va, te], label=f"label_{h}")
    horizons.append({"horizon_months": h,
                     "rule_pr_auc": average_precision(te_.label.to_numpy(), te_.is_spike_now.to_numpy()),
                     **evaluate(v, te_)})
    print(horizons[-1], flush=True)
    pd.DataFrame(horizons).to_csv(f"{OUT}/horizons.csv", index=False)

# ---- rolling backtests (12): untuned parameters, so 2022 choices cannot leak back ----
back = []
for year in range(2015, 2026):
    y = F.year("target_1")
    # train through year-2, validate (threshold) on year-1, test on year
    tr, va, te = df.filter(y <= year - 2), df.filter(y == year - 1), df.filter(y == year)
    (v, te_), seconds, _ = fit_score("gbt", DEFAULTS["gbt"], P.BASE, tr, [va, te])
    back.append({"test_year": year, "fit_seconds": seconds,
                 "rule_pr_auc": average_precision(te_.label.to_numpy(), te_.is_spike_now.to_numpy()),
                 **evaluate(v, te_)})
    print(year, back[-1]["test_pr_auc"], flush=True)
    pd.DataFrame(back).to_csv(f"{OUT}/backtests.csv", index=False)
spark.stop()
