import ast
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from serving.artifact import load_artifact, model_only_proba, score_rows
from src.data import PROJECT_ROOT

SERVING_DIR = PROJECT_ROOT / "serving"
BANNED_IN_SERVING = {"src", "sklearn", "pandas", "scipy", "matplotlib", "joblib"}


@pytest.fixture(scope="module")
def artifact():
    return load_artifact()


def _imports(path):
    tree = ast.parse(Path(path).read_text())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_serving_never_imports_the_training_stack():
    for path in sorted(SERVING_DIR.glob("*.py")):
        leaked = _imports(path) & BANNED_IN_SERVING
        assert not leaked, f"{path.name} imports {sorted(leaked)}"


def test_the_dependency_only_points_one_way():
    # src may import serving; serving may never import src
    assert any("serving" in _imports(p) for p in (PROJECT_ROOT / "src").glob("*.py"))


def test_numpy_inference_matches_sklearn_exactly(artifact, splits):
    _, _, test, _ = splits
    rows = test.head(200).to_dict("records")

    reference = LogisticRegression()
    reference.coef_ = np.array([artifact["coefficients"]])
    reference.intercept_ = np.array([artifact["intercept"]])
    reference.classes_ = np.array([0, 1])

    from src.features import encode_frame
    X, _ = encode_frame(artifact["spec"], test.head(200))

    assert np.allclose(model_only_proba(artifact, rows),
                       reference.predict_proba(X)[:, 1], atol=1e-12)


def test_artifact_declares_everything_serving_needs(artifact):
    for key in ("artifact_id", "threshold", "coefficients", "spec",
                "training_window", "created_at"):
        assert key in artifact


def test_coefficient_count_matches_the_spec_width(artifact):
    from serving.encode import expanded_names
    assert len(artifact["coefficients"]) == len(expanded_names(artifact["spec"]))


def test_a_truncated_artifact_is_rejected(tmp_path, artifact):
    bad = dict(artifact)
    bad.pop("threshold")
    path = tmp_path / "artifact.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="missing keys"):
        load_artifact(path)


def test_an_artifact_whose_width_disagrees_is_rejected(tmp_path, artifact):
    bad = dict(artifact)
    bad["coefficients"] = artifact["coefficients"][:-1]
    path = tmp_path / "artifact.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="coefficients"):
        load_artifact(path)


def test_a_missing_artifact_is_reported_clearly(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_artifact(tmp_path / "nope.json")


def test_unknown_levels_are_served_by_the_fallback(artifact, splits):
    _, _, test, _ = splits
    row = test.iloc[0].to_dict()
    row["job"] = "astronaut"
    result = score_rows(artifact, [row])[0]
    assert result["path"] == "fallback"
    assert result["unknown_fields"] == ["job"]
    assert result["probability"] == pytest.approx(
        artifact["training_window"]["base_rate"], abs=1e-6)


def test_known_rows_are_served_by_the_model(artifact, splits):
    _, _, test, _ = splits
    rows = test[test.month != "sep"].head(20).to_dict("records")
    assert all(r["path"] == "model" for r in score_rows(artifact, rows))


def test_decision_follows_the_threshold(artifact, splits):
    _, _, test, _ = splits
    rows = test.head(50).to_dict("records")
    for r in score_rows(artifact, rows):
        expected = "contact" if r["probability"] >= artifact["threshold"] else "skip"
        assert r["decision"] == expected
