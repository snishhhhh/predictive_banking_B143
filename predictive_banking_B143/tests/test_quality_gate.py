import json

from src.quality_gate import MIN_TEST_LIFT, check


def _files(tmp_path, lift=1.5, pr_auc=0.6, fallback=5.0, reconciles=True,
           selected=None, artifact_config=None):
    selected = selected or {"feature_set": "full", "C": 0.1, "class_weight": None}
    metrics = {
        "artifact_id": "abc123abc123",
        "split_manifest": {"reconciles": reconciles},
        "selection": {"selected": selected},
        "test": {"lift_over_base_rate": lift, "pr_auc": pr_auc,
                 "fallback_pct_of_test": fallback},
    }
    artifact = {
        "artifact_id": "abc123abc123",
        "selected_config": artifact_config or selected,
        "spec": {"feature_set": (artifact_config or selected)["feature_set"]},
    }
    m = tmp_path / "metrics.json"
    a = tmp_path / "artifact.json"
    m.write_text(json.dumps(metrics))
    a.write_text(json.dumps(artifact))
    return m, a


def test_the_committed_metrics_pass_the_gate():
    assert check() == []


def test_a_lift_regression_fails_the_build(tmp_path):
    problems = check(*_files(tmp_path, lift=MIN_TEST_LIFT - 0.01))
    assert any("lift" in p for p in problems)


def test_a_pr_auc_regression_fails_the_build(tmp_path):
    assert any("PR-AUC" in p for p in check(*_files(tmp_path, pr_auc=0.1)))


def test_too_many_fallback_rows_fails_the_build(tmp_path):
    assert any("fallback" in p for p in check(*_files(tmp_path, fallback=90.0)))


def test_an_unreconciled_manifest_fails_the_build(tmp_path):
    assert any("reconcile" in p for p in check(*_files(tmp_path, reconciles=False)))


def test_shipping_a_config_that_was_not_selected_fails_the_build(tmp_path):
    problems = check(*_files(
        tmp_path,
        selected={"feature_set": "full", "C": 0.1, "class_weight": None},
        artifact_config={"feature_set": "no_calendar", "C": 1.0, "class_weight": None}))
    assert any("selected config" in p for p in problems)


def test_a_missing_metrics_file_fails_the_build(tmp_path):
    assert any("missing" in p for p in check(tmp_path / "a.json", tmp_path / "b.json"))
