"""Exact metrics on the driver from one collect per scored split (issue 2).

Replaces one Spark job per candidate threshold. Validation and test splits are
small (tens of thousands of rows), so (label, score) pairs fit on the driver.
Average precision is the step-function version, so yes/no scores are not
inflated by linear interpolation.
"""
import numpy as np


def _curve(y, s):
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]   # end of each tied block
    tp = np.cumsum(y)[last]
    return s[last], tp, (last + 1) - tp


def average_precision(y, s):
    if y.sum() == 0:
        return float("nan")
    _, tp, fp = _curve(y, s)
    recall = np.r_[0.0, tp / y.sum()]
    return float(np.sum(np.diff(recall) * tp / (tp + fp)))


def roc_auc(y, s):
    pos, neg = y.sum(), len(y) - y.sum()
    if pos == 0 or neg == 0:
        return float("nan")
    _, tp, fp = _curve(y, s)
    x, h = np.r_[0.0, fp / neg], np.r_[0.0, tp / pos]
    return float(np.sum(np.diff(x) * (h[1:] + h[:-1]) / 2))


def best_threshold(y, s):
    """Score cut-off with the highest F1."""
    thr, tp, fp = _curve(y, s)
    f1 = 2 * tp / (tp + fp + y.sum())
    return float(thr[np.argmax(f1)])


def at_threshold(y, s, thr):
    p = s >= thr
    tp = float(np.sum(p & (y == 1)))
    prec, rec = tp / max(p.sum(), 1), tp / max(y.sum(), 1)
    return {"precision": float(prec), "recall": float(rec),
            "f1": float(2 * prec * rec / max(prec + rec, 1e-12))}


def evaluate(val, test):
    """val and test are pandas frames with columns label, score."""
    vy, vs = val.label.to_numpy(), val.score.to_numpy()
    ty, ts = test.label.to_numpy(), test.score.to_numpy()
    thr = best_threshold(vy, vs)
    return {"val_pr_auc": average_precision(vy, vs), "test_pr_auc": average_precision(ty, ts),
            "test_roc_auc": roc_auc(ty, ts), "threshold": thr, **at_threshold(ty, ts, thr),
            "test_rows": int(len(ty)), "test_spike_rate": float(ty.mean())}
