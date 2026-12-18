"""Feature encoding, in plain numpy.

This is the inference core. It imports nothing from src/ and does not need
sklearn or pandas, so the serving image carries none of the training stack.
Training imports this module to encode its evaluation rows, which is what
guarantees that evaluation and serving transform a row identically. The
dependency only ever points this way: src -> serving, never the reverse.
"""
import numpy as np

UNKNOWN = "__unknown__"


def expanded_names(spec):
    """Column names of the encoded matrix, in order."""
    names = list(spec["numeric"])
    for col in spec["categorical"]:
        names += [f"{col}={level}" for level in spec["vocab"][col]]
    return names


def encode_rows(spec, rows):
    """Encode raw rows into the model matrix.

    rows is a list of dicts keyed by raw column name. Returns the matrix and,
    for each row, the list of fields holding a level unseen in training. An
    unseen level encodes as all zeros across that field's block, which is the
    same thing sklearn's handle_unknown="ignore" does, made explicit so the
    API can report it instead of hiding it.
    """
    numeric, categorical = spec["numeric"], spec["categorical"]
    required = set(numeric) | set(categorical)

    X = np.zeros((len(rows), len(expanded_names(spec))), dtype=np.float64)
    unknown = []

    for i, row in enumerate(rows):
        missing = required - set(row)
        if missing:
            raise KeyError(f"row {i} is missing fields: {sorted(missing)}")

        for j, col in enumerate(numeric):
            value = float(row[col])
            X[i, j] = (value - spec["mean"][col]) / spec["scale"][col]

        offset = len(numeric)
        unseen = []
        for col in categorical:
            vocab = spec["vocab"][col]
            level = str(row[col])
            if level in vocab:
                X[i, offset + vocab.index(level)] = 1.0
            else:
                unseen.append(col)       # block stays all zeros
            offset += len(vocab)
        unknown.append(unseen)

    return X, unknown


def predict_proba(artifact, X):
    """Probability of subscription. Mirrors sklearn's logistic sigmoid."""
    z = X @ np.asarray(artifact["coefficients"], dtype=np.float64)
    z += float(artifact["intercept"])
    return 1.0 / (1.0 + np.exp(-z))
