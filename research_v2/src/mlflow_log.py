"""Issue 11: log grid points, chosen models and feature sets to a local MLflow store."""
import json
import pandas as pd, mlflow
from common import OUT

mlflow.set_tracking_uri(f"sqlite:///{OUT}/mlflow.db")
mlflow.set_experiment("acled-escalation")
for r in pd.read_csv(f"{OUT}/tuning_grid.csv").itertuples():
    with mlflow.start_run(run_name=f"grid-{r.model}"):
        mlflow.set_tags({"stage": "grid", "model": r.model})
        mlflow.log_params(json.loads(r.params))
        mlflow.log_metrics({"val_pr_auc": r.val_pr_auc, "fit_seconds": r.fit_seconds})
with open(f"{OUT}/tuned_models.json") as f:
    selected = json.load(f)
for name, res in selected.items():
    if name.startswith("_"):
        continue
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"stage": "selected", "model": name.split()[0]})
        mlflow.log_params(res["params"])
        mlflow.log_metrics({k: v for k, v in res.items() if k != "params"})
for r in pd.read_csv(f"{OUT}/feature_sets.csv").to_dict("records"):
    with mlflow.start_run(run_name=f"{r['features']} [{r['group']}]"):
        mlflow.set_tags({"stage": "features", "features": r["features"], "group": r["group"]})
        mlflow.log_metrics({k: v for k, v in r.items() if isinstance(v, (int, float)) and v == v})
print("runs logged:", len(mlflow.search_runs()))
