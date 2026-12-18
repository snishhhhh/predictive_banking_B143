"""Sweeps, model comparison, slice analysis and the evaluation audit.

Writes JSON and markdown to reports/. Nothing here is typed by hand into a
figure or a report: figures.py reads only the JSON this module produces.

    python -m src.experiments
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src import metrics as M
from src.data import PROJECT_ROOT, load_splits
from src.features import encode_frame, fit_spec

REPORTS = PROJECT_ROOT / "reports"
MIN_GROUP = 50          # below this, report the number and draw no conclusion


def _lr(**kw):
    return LogisticRegression(max_iter=5000, random_state=42, **kw)


def _rf(**kw):
    return RandomForestClassifier(n_estimators=200, max_depth=10,
                                  min_samples_leaf=5, max_features=0.5,
                                  random_state=42, n_jobs=-1, **kw)


def _fit_predict(model, train, score, feature_set="full"):
    spec = fit_spec(train, feature_set)
    Xtr, _ = encode_frame(spec, train)
    Xte, unknown = encode_frame(spec, score)
    model.fit(Xtr, train.target.to_numpy())
    return model.predict_proba(Xte)[:, 1], unknown


def heuristic(df):
    """Non-learned baseline: prior success first, then prior contact count.

    This is the obvious thing a campaign manager would do without a model,
    and it is what the model has to beat to justify existing.
    """
    return ((df.poutcome == "success").to_numpy(dtype=float) * 10
            + df.previous.clip(upper=9).to_numpy(dtype=float) / 10)


def split_comparison(df_train, df_val, df_test):
    """The headline: the same models under a random split and a time split.

    PR-AUC is not comparable across the two because their base rates differ,
    so both are reported as lift over their own base rate.
    """
    out = []
    full = pd.concat([df_train, df_val, df_test], ignore_index=True)

    # random split, matched on test size, which is how this dataset is
    # usually benchmarked and what the original repo did
    itr, ite = train_test_split(np.arange(len(full)), test_size=len(df_test),
                                random_state=42, stratify=full.target)
    rnd_tr, rnd_te = full.iloc[itr], full.iloc[ite]

    for split_name, tr, te in [("random", rnd_tr, rnd_te),
                               ("time", pd.concat([df_train, df_val],
                                                  ignore_index=True), df_test)]:
        y = te.target.to_numpy()
        for model_name, model in [("logistic_regression", _lr()),
                                  ("random_forest", _rf())]:
            p, _ = _fit_predict(model, tr, te)
            out.append({"split": split_name, "model": model_name,
                        "test_rows": len(te),
                        "base_rate_pct": round(M.base_rate(y) * 100, 2),
                        "pr_auc": round(M.pr_auc(y, p), 4),
                        "lift": round(M.lift(y, p), 4),
                        "roc_auc": round(M.roc_auc(y, p), 4)})
        p = heuristic(te)
        out.append({"split": split_name, "model": "heuristic_baseline",
                    "test_rows": len(te),
                    "base_rate_pct": round(M.base_rate(y) * 100, 2),
                    "pr_auc": round(M.pr_auc(y, p), 4),
                    "lift": round(M.lift(y, p), 4),
                    "roc_auc": round(M.roc_auc(y, p), 4)})
    return out


def model_comparison(fit_data, test, threshold):
    """Paired comparison of the shipped model against its alternatives."""
    y = test.target.to_numpy()
    p_lr, _ = _fit_predict(_lr(C=0.1), fit_data, test)
    p_rf, _ = _fit_predict(_rf(), fit_data, test)
    p_hr = heuristic(test)

    preds = {"logistic_regression": p_lr, "random_forest": p_rf,
             "heuristic_baseline": p_hr}
    # the heuristic is a ranking, not a probability, so it is thresholded at
    # its own median rather than at the model's probability cut
    cuts = {"logistic_regression": threshold, "random_forest": threshold,
            "heuristic_baseline": float(np.median(p_hr))}

    summary = {k: {"lift": round(M.lift(y, v), 4),
                   "pr_auc": round(M.pr_auc(y, v), 4),
                   "roc_auc": round(M.roc_auc(y, v), 4),
                   "threshold": round(cuts[k], 4)}
               for k, v in preds.items()}

    comparisons = []
    for other in ("random_forest", "heuristic_baseline"):
        a = (p_lr >= cuts["logistic_regression"]).astype(int)
        b = (preds[other] >= cuts[other]).astype(int)
        comparisons.append({
            "a": "logistic_regression", "b": other,
            "mcnemar": M.mcnemar(y, a, b),
            "paired_bootstrap_lift_diff":
                M.paired_bootstrap_lift_diff(y, p_lr, preds[other],
                                             n_boot=2000, seed=0),
        })
    return {"per_model": summary, "paired_comparisons": comparisons}, preds


def slice_analysis(test, p, threshold):
    """Group the per-row scores from one evaluation, never refit per group."""
    df = test.copy()
    df["p"] = p
    df["age_band"] = pd.cut(df.age, [0, 30, 40, 50, 60, 200],
                            labels=["<=30", "31-40", "41-50", "51-60", "60+"])

    out = {}
    for column in ("age_band", "job", "marital", "education"):
        rows = []
        for value, g in df.groupby(column, observed=True):
            y = g.target.to_numpy()
            entry = {"group": str(value), "rows": len(g),
                     "base_rate_pct": round(M.base_rate(y) * 100, 2),
                     "reportable": len(g) >= MIN_GROUP}
            if y.min() == y.max():
                entry["note"] = "single-class group, no PR-AUC"
            else:
                entry["lift"] = round(M.lift(y, g.p.to_numpy()), 4)
                entry["recall"] = M.confusion(y, g.p.to_numpy(),
                                              threshold)["recall"]
            rows.append(entry)
        out[column] = sorted(rows, key=lambda r: -r["rows"])
    return out


def population_audit(manifest, test, unknown, threshold):
    """Account for every row between the source file and the headline metric."""
    held_out = len(test)
    with_unknown = int(sum(1 for u in unknown if u))
    served = held_out - with_unknown
    contacted = int((np.asarray(test["p"]) >= threshold).sum())

    audit = {
        "source_rows": manifest["source_rows"],
        "rows_in_train": manifest["partitions"][0]["rows"],
        "rows_in_validation": manifest["partitions"][1]["rows"],
        "rows_held_out_for_test": held_out,
        "held_out_dropped_for_unknown_category": 0,
        "held_out_served_by_model": served,
        "held_out_served_by_fallback": with_unknown,
        "held_out_scored_in_headline_metric": held_out,
        "of_those_contacted_at_threshold": contacted,
        "reconciles": (
            manifest["partitions"][0]["rows"]
            + manifest["partitions"][1]["rows"]
            + held_out == manifest["source_rows"]
            and served + with_unknown == held_out
        ),
        "headline_metric_covers":
            "all held-out rows, including those served by the fallback path",
        "headline_metric_excludes":
            "nothing; no test row is dropped, and unknown-category rows are "
            "scored by the fallback and counted",
    }
    return audit


def drift_series(train, val, test):
    """Monthly volume and subscription rate, with the partition each falls in.

    This is the finding the whole evaluation design rests on, so it is
    measured and written out rather than asserted.
    """
    frames = [("train", train), ("validation", val), ("test", test)]
    rows = []
    for name, part in frames:
        g = part.groupby(part.date.dt.to_period("M"))
        for period, chunk in g:
            rows.append({"month": str(period), "partition": name,
                         "rows": len(chunk),
                         "base_rate_pct": round(chunk.target.mean() * 100, 2)})
    return sorted(rows, key=lambda r: r["month"])


def _md_table(rows, columns, title):
    lines = [f"### {title}", "",
             "| " + " | ".join(columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def main():
    train, val, test, manifest = load_splits()
    fit_data = pd.concat([train, val], ignore_index=True)

    artifact = json.loads((PROJECT_ROOT / "models" / "artifact.json").read_text())
    threshold = float(artifact["threshold"])

    splits = split_comparison(train, val, test)
    comparison, preds = model_comparison(fit_data, test, threshold)

    test = test.copy()
    test["p"] = preds["logistic_regression"]
    _, unknown = encode_frame(artifact["spec"], test)

    slices = slice_analysis(test, test.p.to_numpy(), threshold)
    audit = population_audit(manifest, test, unknown, threshold)

    results = {"artifact_id": artifact["artifact_id"],
               "threshold": threshold,
               "drift_series": drift_series(train, val, test),
               "split_comparison": splits,
               "model_comparison": comparison,
               "slices": slices,
               "population_audit": audit}

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "experiments.json").write_text(json.dumps(results, indent=2))

    md = ["# Experiment results", "",
          f"Artifact `{artifact['artifact_id']}`. Threshold {threshold}.", "",
          _md_table(splits, ["split", "model", "base_rate_pct", "pr_auc",
                             "lift", "roc_auc"],
                    "Random split versus time split"),
          _md_table([{"model": k, **v} for k, v in
                     comparison["per_model"].items()],
                    ["model", "lift", "pr_auc", "roc_auc", "threshold"],
                    "Models on the time-split test partition")]
    for column, rows in slices.items():
        md.append(_md_table(rows, ["group", "rows", "base_rate_pct", "lift",
                                   "recall", "reportable"],
                            f"Performance by {column.replace('_', ' ')}"))
    md.append("### Evaluation population audit\n")
    md += [f"- {k}: {v}" for k, v in audit.items()]
    (REPORTS / "experiments.md").write_text("\n".join(md) + "\n")
    return results


if __name__ == "__main__":
    r = main()
    print("split comparison (lift over each partition's own base rate):")
    for row in r["split_comparison"]:
        print(f"  {row['split']:<7}{row['model']:<21}base={row['base_rate_pct']:>5}%  "
              f"lift={row['lift']:.3f}x  roc={row['roc_auc']:.3f}")
    print("\npaired comparisons:")
    for c in r["model_comparison"]["paired_comparisons"]:
        m, b = c["mcnemar"], c["paired_bootstrap_lift_diff"]
        print(f"  {c['a']} vs {c['b']}: McNemar p={m['p_value']:.3g} "
              f"(discordant n={m['discordant']}, {m['method']}); "
              f"lift diff {b['observed_diff']} CI [{b['ci_low']}, {b['ci_high']}]")
    print(f"\naudit reconciles: {r['population_audit']['reconciles']}")
