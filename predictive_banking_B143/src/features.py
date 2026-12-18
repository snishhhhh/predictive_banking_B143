"""Fit the encoding spec on training data only.

The spec holds everything serving needs: which columns, their training means
and scales, and the vocabulary of each categorical column. It is plain JSON,
so the serving image reconstructs the transform without sklearn.
"""
import numpy as np

from serving.encode import encode_rows, expanded_names

NUMERIC = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
               "contact", "month", "poutcome"]

# day and month encode position in the campaign calendar, which is exactly
# what the model is being asked to generalise across. Whether keeping them
# helps is decided on validation, not by assumption.
FEATURE_SETS = {
    "full": (NUMERIC, CATEGORICAL),
    "no_calendar": ([c for c in NUMERIC if c != "day"],
                    [c for c in CATEGORICAL if c != "month"]),
}


def fit_spec(train, feature_set="full"):
    """Measure means, scales and vocabularies from the training partition."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {feature_set!r}")
    numeric, categorical = FEATURE_SETS[feature_set]

    mean, scale = {}, {}
    for col in numeric:
        values = train[col].to_numpy(dtype=np.float64)
        mean[col] = float(values.mean())
        sd = float(values.std())                 # population sd, as sklearn uses
        # a constant column must not divide by zero
        scale[col] = sd if sd > 0 else 1.0

    vocab = {col: sorted(train[col].astype(str).unique()) for col in categorical}

    return {
        "feature_set": feature_set,
        "numeric": list(numeric),
        "categorical": list(categorical),
        "mean": mean,
        "scale": scale,
        "vocab": vocab,
    }


def encode_frame(spec, df):
    """Encode a dataframe through the serving encoder.

    Deliberately routed through serving.encode rather than a fast vectorised
    copy: one implementation means evaluation and production cannot drift
    apart. It costs about a second per 45k rows, which is irrelevant here.
    """
    columns = list(spec["numeric"]) + list(spec["categorical"])
    rows = df[columns].to_dict("records")
    return encode_rows(spec, rows)


def feature_width(spec):
    return len(expanded_names(spec))
