"""Train, select on validation, refit, score test once, save the artifact.

Order matters and is enforced by the structure of this file: the test
partition is read in exactly one place, after selection is finished and the
model has been refitted on train+validation.

    python src/train.py --contact-cost 8 --subscription-value 80
"""
import argparse
import hashlib
import importlib.metadata as md
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from serving.encode import expanded_names
from src import metrics as M
from src.data import PROJECT_ROOT, load_splits
from src.features import FEATURE_SETS, encode_frame, fit_spec

ARTIFACT_PATH = PROJECT_ROOT / "models" / "artifact.json"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"

# Campaign economics. These are an assumption, not a measurement: replace
# them with figures you can defend. Everything downstream reads them from
# here, and the break-even threshold is cost / value.
CONTACT_COST = 8.0
SUBSCRIPTION_VALUE = 80.0

PINNED = ["numpy", "pandas", "scikit-learn", "scipy"]

GRID = [
    {"feature_set": fs, "C": c, "class_weight": cw}
    for fs in FEATURE_SETS
    for c in (0.01, 0.1, 1.0)
    for cw in (None, "balanced")
]


def _fit(train, config):
    """Fit the spec on this partition and a logistic regression on top."""
    spec = fit_spec(train, config["feature_set"])
    X, _ = encode_frame(spec, train)
    model = LogisticRegression(
        C=config["C"],
        class_weight=config["class_weight"],
        max_iter=5000,
        random_state=42,
    ).fit(X, train.target.to_numpy())
    return spec, model


def _proba(spec, model, df):
    X, unknown = encode_frame(spec, df)
    return model.predict_proba(X)[:, 1], unknown


def select_on_validation(train, val):
    """Rank every candidate on validation. Test is not touched here."""
    results = []
    for config in GRID:
        spec, model = _fit(train, config)
        p, unknown = _proba(spec, model, val)
        results.append({
            **config,
            "val_lift": round(M.lift(val.target, p), 4),
            "val_pr_auc": round(M.pr_auc(val.target, p), 4),
            "val_roc_auc": round(M.roc_auc(val.target, p), 4),
            "val_rows_with_unknown": int(sum(1 for u in unknown if u)),
            "features": len(expanded_names(spec)),
        })
    results.sort(key=lambda r: -r["val_lift"])
    return results


def main(contact_cost, subscription_value, artifact_path, metrics_path):
    train, val, test, manifest = load_splits()

    # 1. select ---------------------------------------------------------
    leaderboard = select_on_validation(train, val)
    selected = {k: leaderboard[0][k] for k in ("feature_set", "C", "class_weight")}

    # The threshold is set by the cost ratio, which does not depend on the
    # base rate. What validation's F1 optimum would have chosen is recorded
    # alongside it as a contrast, never applied.
    spec_sel, model_sel = _fit(train, selected)
    val_p, _ = _proba(spec_sel, model_sel, val)
    threshold = contact_cost / subscription_value
    val_f1_choice = M.best_threshold_by_f1(val.target, val_p)
    val_profit_choice = M.best_threshold_by_profit(
        val.target, val_p, contact_cost, subscription_value)

    # 2. refit on train+validation --------------------------------------
    fit_data = pd.concat([train, val], ignore_index=True)
    spec, model = _fit(fit_data, selected)

    # 3. score test, once ------------------------------------------------
    test_p, test_unknown = _proba(spec, model, test)
    y_test = test.target.to_numpy()

    served = np.array([not u for u in test_unknown])
    test_metrics = {
        "rows": len(test),
        "base_rate_pct": round(M.base_rate(y_test) * 100, 2),
        "pr_auc": round(M.pr_auc(y_test, test_p), 4),
        "lift_over_base_rate": round(M.lift(y_test, test_p), 4),
        "roc_auc": round(M.roc_auc(y_test, test_p), 4),
        "at_threshold": M.profit(y_test, test_p, threshold,
                                 contact_cost, subscription_value),
        "decile_gain": M.decile_gain(y_test, test_p),
        "threshold_sweep": M.threshold_sweep(y_test, test_p, contact_cost,
                                             subscription_value),
        "rows_served_by_model": int(served.sum()),
        "rows_on_fallback_path": int((~served).sum()),
        "fallback_pct_of_test": round(float((~served).mean() * 100), 2),
    }

    # 4. save -------------------------------------------------------------
    coefficients = model.coef_.ravel().tolist()
    payload = json.dumps({"spec": spec, "coef": coefficients}, sort_keys=True)
    artifact = {
        "artifact_id": hashlib.sha256(payload.encode()).hexdigest()[:12],
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": "logistic_regression",
        "selected_config": selected,
        "threshold": round(threshold, 6),
        "threshold_rule": "contact_cost / subscription_value",
        "intercept": float(model.intercept_[0]),
        "coefficients": coefficients,
        "feature_names": expanded_names(spec),
        "spec": spec,
        "training_window": {
            "start": str(fit_data.date.min().date()),
            "end": str(fit_data.date.max().date()),
            "rows": len(fit_data),
            "base_rate": round(float(fit_data.target.mean()), 6),
        },
        "economics": {"contact_cost": contact_cost,
                      "subscription_value": subscription_value},
        "metrics": {"test_lift": test_metrics["lift_over_base_rate"],
                    "test_pr_auc": test_metrics["pr_auc"]},
        "reproducibility": {
            "claim": "identical given these pinned versions",
            "versions": {p: md.version(p) for p in PINNED},
        },
    }
    Path(artifact_path).parent.mkdir(parents=True, exist_ok=True)
    Path(artifact_path).write_text(json.dumps(artifact, indent=2))

    report = {
        "generated_at": artifact["created_at"],
        "artifact_id": artifact["artifact_id"],
        "split_manifest": manifest,
        "selection": {
            "selected": selected,
            "selected_on": "validation lift over base rate",
            "leaderboard": leaderboard,
            "threshold_applied": round(threshold, 6),
            "threshold_rule": "contact_cost / subscription_value",
            "validation_f1_optimum_not_applied": val_f1_choice,
            "validation_profit_optimum_not_applied": val_profit_choice,
        },
        "test": test_metrics,
        "economics": artifact["economics"],
    }
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_path).write_text(json.dumps(report, indent=2))
    return artifact, report


def _cli():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--contact-cost", type=float, default=CONTACT_COST)
    ap.add_argument("--subscription-value", type=float, default=SUBSCRIPTION_VALUE)
    ap.add_argument("--artifact", default=str(ARTIFACT_PATH))
    ap.add_argument("--metrics", default=str(METRICS_PATH))
    return ap.parse_args()


if __name__ == "__main__":
    args = _cli()
    artifact, report = main(args.contact_cost, args.subscription_value,
                            args.artifact, args.metrics)
    s = report["selection"]
    t = report["test"]
    print(f"artifact {artifact['artifact_id']}  ->  {args.artifact}")
    print(f"selected {s['selected']}  (val lift {s['leaderboard'][0]['val_lift']})")
    f1 = s["validation_f1_optimum_not_applied"]["threshold"]
    print(f"threshold applied {s['threshold_applied']} by cost rule; "
          f"validation F1 optimum would have been {f1}")
    print(f"test lift {t['lift_over_base_rate']}x over a "
          f"{t['base_rate_pct']}% base rate, roc_auc {t['roc_auc']}")
    print(f"fallback path served {t['rows_on_fallback_path']} of {t['rows']} test rows "
          f"({t['fallback_pct_of_test']}%)")
