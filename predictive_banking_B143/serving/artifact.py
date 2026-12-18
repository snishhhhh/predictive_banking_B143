"""Load the trained artifact and score rows. Plain numpy only."""
import json
from pathlib import Path

import numpy as np

from serving.encode import encode_rows, predict_proba

DEFAULT_ARTIFACT = Path(__file__).resolve().parents[1] / "models" / "artifact.json"

REQUIRED_KEYS = [
    "artifact_id", "created_at", "model", "threshold", "intercept",
    "coefficients", "spec", "training_window", "metrics",
]


def load_artifact(path=DEFAULT_ARTIFACT):
    """Read and check the artifact. Fails rather than serving a bad one."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"artifact not found at {path}")

    artifact = json.loads(path.read_text())

    missing = [k for k in REQUIRED_KEYS if k not in artifact]
    if missing:
        raise ValueError(f"artifact is missing keys: {missing}")

    from serving.encode import expanded_names
    width = len(expanded_names(artifact["spec"]))
    if len(artifact["coefficients"]) != width:
        raise ValueError(
            f"artifact has {len(artifact['coefficients'])} coefficients but "
            f"its spec expands to {width} columns"
        )
    return artifact


def score_rows(artifact, rows):
    """Score rows and say which path served each one.

    A row whose categorical levels were all seen in training is served by the
    model. A row with any unseen level has part of its feature vector zeroed,
    so the model's output is not trustworthy for it; those rows fall back to
    the training base rate and are labelled as such. Serving applies exactly
    the rule the evaluation audit counts.
    """
    X, unknown = encode_rows(artifact["spec"], rows)
    model_p = predict_proba(artifact, X)
    fallback_p = float(artifact["training_window"]["base_rate"])
    threshold = float(artifact["threshold"])

    results = []
    for i, unseen in enumerate(unknown):
        served_by_model = not unseen
        p = float(model_p[i]) if served_by_model else fallback_p
        results.append({
            "probability": round(p, 6),
            "decision": "contact" if p >= threshold else "skip",
            "path": "model" if served_by_model else "fallback",
            "unknown_fields": unseen,
        })
    return results


def model_only_proba(artifact, rows):
    """Raw model output ignoring the fallback rule. Used by parity tests."""
    X, _ = encode_rows(artifact["spec"], rows)
    return np.asarray(predict_proba(artifact, X))
