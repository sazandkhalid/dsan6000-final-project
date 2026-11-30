"""Optional MLflow tracking: one MLflow run per model, with its params, metrics and fit time.

Does nothing when mlflow is not installed or MLFLOW_DISABLE=1, and never raises: a tracking
problem prints a warning and the pipeline carries on.

Environment:
  MLFLOW_DISABLE=1          turn tracking off
  MLFLOW_TRACKING_URI       where runs go (default: SQLite file mlruns/mlflow.db in the repo)
  MLFLOW_EXPERIMENT_NAME    experiment name (default: acled-escalation)
View the runs from the repo root with:  mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
"""
import math, os

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "mlruns"))
_state = {"ready": None}   # None = not tried yet, True = usable, False = off


def _mlflow():
    """Return the configured mlflow module, or None if tracking is off."""
    if _state["ready"] is False or os.environ.get("MLFLOW_DISABLE") == "1":
        return None
    try:
        import mlflow
        if _state["ready"] is None:
            local = not os.environ.get("MLFLOW_TRACKING_URI")   # read first: set_tracking_uri sets it
            exp = os.environ.get("MLFLOW_EXPERIMENT_NAME", "acled-escalation")
            if local:
                os.makedirs(_ROOT, exist_ok=True)
                mlflow.set_tracking_uri("sqlite:///" + os.path.join(_ROOT, "mlflow.db"))
                if mlflow.get_experiment_by_name(exp) is None:
                    mlflow.create_experiment(exp, artifact_location=os.path.join(_ROOT, "artifacts"))
            mlflow.set_experiment(exp)
            _state["ready"] = True
        return mlflow
    except ImportError:
        _state["ready"] = False
    except Exception as e:   # bad URI, unreachable server, ...
        print(f"[tracking] MLflow off: {e!r}", flush=True)
        _state["ready"] = False
    return None


def enabled():
    return _mlflow() is not None


def estimator_params(est):
    """Params explicitly set on an MLlib estimator, e.g. {'maxIter': 100, 'regParam': 0.001}."""
    return {p.name: est.getOrDefault(p) for p in est.params if est.isSet(p)}


def log_run(name, params=None, metrics=None, tags=None):
    """Log one model as one MLflow run. Returns the run id, or None if tracking is off.

    metrics: dict such as the one evaluate() returns; non-numeric and NaN values are skipped.
    """
    mlflow = _mlflow()
    if mlflow is None:
        return None
    try:
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({k: v for k, v in (params or {}).items() if v is not None})
            mlflow.log_metrics({k: float(v) for k, v in (metrics or {}).items()
                                if isinstance(v, (int, float)) and not isinstance(v, bool)
                                and not math.isnan(v)})
            if tags:
                mlflow.set_tags(tags)
            return run.info.run_id
    except Exception as e:
        print(f"[tracking] could not log {name!r}: {e!r}", flush=True)
        return None
