"""Metrics for a rare-event campaign target.

Accuracy is useless here: predicting "no" for every customer scores 88.3% on
the full dataset. Every headline number in this project is therefore stated
against its denominator, and PR-AUC is reported as a lift over the base rate
so that figures from partitions with different base rates can be compared.
"""
import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score


def _check_pair(y, a, b):
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    if not (len(y) == len(a) == len(b)):
        raise ValueError(f"lengths differ: y={len(y)} a={len(a)} b={len(b)}")
    if len(y) == 0:
        raise ValueError("empty input")
    return y, a, b


def base_rate(y):
    """Share of positives. This is the PR-AUC of random guessing."""
    return float(np.asarray(y).mean())


def pr_auc(y, p):
    return float(average_precision_score(y, p))


def roc_auc(y, p):
    return float(roc_auc_score(y, p))


def lift(y, p):
    """PR-AUC divided by the base rate. 1.0 means no better than guessing."""
    return pr_auc(y, p) / base_rate(y)


def decile_gain(y, p, n_bins=10):
    """Cumulative positives captured when contacting the top-scoring deciles."""
    y = np.asarray(y)
    order = np.argsort(-np.asarray(p, dtype=np.float64), kind="stable")
    bins = np.array_split(y[order], n_bins)

    total_positives = int(y.sum())
    rows, seen, seen_rows = [], 0, 0
    for i, chunk in enumerate(bins, start=1):
        seen += int(chunk.sum())
        seen_rows += len(chunk)
        rows.append({
            "decile": i,
            "rows": len(chunk),
            "positives": int(chunk.sum()),
            "cumulative_positives": seen,
            "pct_of_all_positives": round(seen / total_positives * 100, 2)
            if total_positives else 0.0,
            "precision_in_decile": round(float(chunk.mean()), 4),
            "cumulative_lift": round((seen / seen_rows) / base_rate(y), 3),
        })
    return rows


def confusion(y, p, threshold):
    """Counts at a decision threshold, with both denominators named."""
    y = np.asarray(y)
    pred = (np.asarray(p) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "threshold": round(float(threshold), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "contacted": tp + fp,
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
        "precision_denominator": "customers contacted",
        "recall_denominator": "actual subscribers in the partition",
    }


def profit(y, p, threshold, contact_cost, subscription_value):
    """Campaign profit at a threshold. Contacting costs; subscribing pays."""
    c = confusion(y, p, threshold)
    gross = c["tp"] * subscription_value
    spend = c["contacted"] * contact_cost
    return {**c, "gross": gross, "spend": spend, "profit": gross - spend}


def best_threshold_by_profit(y, p, contact_cost, subscription_value,
                             grid=None):
    """Threshold maximising expected profit.

    The break-even point is where expected value equals cost, so the
    theoretical optimum sits at contact_cost / subscription_value. That
    ratio does not depend on the base rate, which is why it transfers across
    partitions when a metric-optimised threshold does not.
    """
    grid = np.linspace(0.01, 0.99, 99) if grid is None else np.asarray(grid)
    scored = [profit(y, p, t, contact_cost, subscription_value) for t in grid]
    best = max(scored, key=lambda r: r["profit"])
    return {
        "threshold": best["threshold"],
        "profit": best["profit"],
        "break_even_threshold": round(contact_cost / subscription_value, 4),
        "grid_size": len(grid),
    }


def best_threshold_by_f1(y, p, grid=None):
    """Threshold maximising F1. Kept only as a contrast to the cost rule."""
    grid = np.linspace(0.01, 0.99, 99) if grid is None else np.asarray(grid)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        c = confusion(y, p, t)
        denominator = c["precision"] + c["recall"]
        f1 = 0.0 if denominator == 0 else \
            2 * c["precision"] * c["recall"] / denominator
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return {"threshold": round(best_t, 4), "f1": round(best_f1, 4)}


def threshold_sweep(y, p, contact_cost, subscription_value, grid=None):
    """Precision, recall and profit across the threshold range.

    Figures read this rather than recomputing, so no chart can disagree with
    the metrics file.
    """
    grid = np.linspace(0.02, 0.98, 49) if grid is None else np.asarray(grid)
    rows = []
    for t in grid:
        r = profit(y, p, t, contact_cost, subscription_value)
        rows.append({"threshold": round(float(t), 4),
                     "precision": r["precision"],
                     "recall": r["recall"],
                     "contacted": r["contacted"],
                     "profit": r["profit"]})
    return rows


def mcnemar(y, pred_a, pred_b):
    """Paired test for two classifiers on the same rows.

    Wilcoxon signed-rank does not apply: a customer receives one prediction,
    not a ranked list, so there is no per-subject score to rank. McNemar is
    the paired non-parametric test for this shape. It uses only the
    discordant pairs, the cases one model gets right and the other wrong, so
    the effective sample size is n01 + n10 and must be reported with the
    p-value.
    """
    y, a, b = _check_pair(y, pred_a, pred_b)
    for name, arr in (("y", y), ("pred_a", a), ("pred_b", b)):
        if not set(np.unique(arr)) <= {0, 1}:
            raise ValueError(f"{name} must be binary 0/1")

    a_right, b_right = (a == y), (b == y)
    n01 = int((~a_right & b_right).sum())   # only b correct
    n10 = int((a_right & ~b_right).sum())   # only a correct
    discordant = n01 + n10

    if discordant == 0:
        return {"n01": 0, "n10": 0, "discordant": 0, "statistic": None,
                "p_value": 1.0, "method": "no discordant pairs",
                "note": "models agree on every row; the test cannot separate them"}

    if discordant < 25:
        p = float(stats.binomtest(min(n01, n10), discordant, 0.5).pvalue)
        method, statistic = "exact binomial", None
    else:
        statistic = (abs(n01 - n10) - 1) ** 2 / discordant
        p = float(stats.chi2.sf(statistic, df=1))
        method, statistic = "chi-square with continuity correction", float(statistic)

    return {"n01": n01, "n10": n10, "discordant": discordant,
            "statistic": statistic, "p_value": p, "method": method}


def paired_bootstrap_lift_diff(y, p_a, p_b, n_boot=2000, seed=0, alpha=0.05):
    """Confidence interval for the lift difference between two models.

    Both models are scored on identical resamples, so the pairing is kept and
    the interval reflects the difference rather than two separate noises. The
    p-value says a difference exists; this says how big it is.
    """
    y, p_a, p_b = _check_pair(y, p_a, p_b)
    rng = np.random.default_rng(seed)
    n = len(y)

    observed = lift(y, p_a) - lift(y, p_b)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ys = y[idx]
        if ys.sum() == 0 or ys.sum() == len(ys):
            continue                     # a degenerate resample has no PR-AUC
        diffs.append(lift(ys, p_a[idx]) - lift(ys, p_b[idx]))

    diffs = np.asarray(diffs)
    low, high = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {
        "observed_diff": round(float(observed), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "alpha": alpha,
        "n_boot": n_boot,
        "resamples_used": int(len(diffs)),
        "excludes_zero": bool(low > 0 or high < 0),
    }
