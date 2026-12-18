"""Fail the build if the committed metrics regress below a floor.

Reads reports/metrics.json and models/artifact.json, which are committed, so
CI checks the numbers the repository actually claims rather than retraining
and checking itself.

    python -m src.quality_gate
"""
import json
import sys
from pathlib import Path

from src.data import PROJECT_ROOT

MIN_TEST_LIFT = 1.20          # current: 1.29
MIN_TEST_PR_AUC = 0.48        # current: 0.52
MAX_FALLBACK_PCT = 15.0       # current: 8.94


def check(metrics_path=None, artifact_path=None):
    """Return a list of failures. Empty means the gate passes."""
    metrics_path = Path(metrics_path or PROJECT_ROOT / "reports" / "metrics.json")
    artifact_path = Path(artifact_path or PROJECT_ROOT / "models" / "artifact.json")

    failures = []
    for p in (metrics_path, artifact_path):
        if not p.exists():
            failures.append(f"missing {p.name}; run training before the gate")
    if failures:
        return failures

    metrics = json.loads(metrics_path.read_text())
    artifact = json.loads(artifact_path.read_text())
    test = metrics["test"]

    if test["lift_over_base_rate"] < MIN_TEST_LIFT:
        failures.append(
            f"test lift {test['lift_over_base_rate']} below floor {MIN_TEST_LIFT}")
    if test["pr_auc"] < MIN_TEST_PR_AUC:
        failures.append(
            f"test PR-AUC {test['pr_auc']} below floor {MIN_TEST_PR_AUC}")
    if test["fallback_pct_of_test"] > MAX_FALLBACK_PCT:
        failures.append(
            f"fallback path served {test['fallback_pct_of_test']}% of test, "
            f"ceiling is {MAX_FALLBACK_PCT}%")
    if not metrics["split_manifest"]["reconciles"]:
        failures.append("split manifest does not reconcile")

    # The shipped artifact must use the configuration that was selected,
    # not the default that happened to be in the code.
    selected = metrics["selection"]["selected"]
    if artifact["selected_config"] != selected:
        failures.append(
            f"artifact config {artifact['selected_config']} is not the "
            f"selected config {selected}")
    if artifact["spec"]["feature_set"] != selected["feature_set"]:
        failures.append("artifact spec does not use the selected feature set")
    if artifact["artifact_id"] != metrics["artifact_id"]:
        failures.append("metrics and artifact refer to different artifacts")
    return failures


if __name__ == "__main__":
    problems = check()
    for p in problems:
        print(f"FAIL {p}")
    if problems:
        sys.exit(1)
    print("quality gate passed")
