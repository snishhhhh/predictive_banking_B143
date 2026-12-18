"""Shared fixtures. Synthetic frames keep unit tests independent of the data."""
import numpy as np
import pandas as pd
import pytest

from src.data import EXPECTED_COLUMNS, MONTHS, add_calendar, add_target, load_splits


def make_frame(months, days=None, y=None):
    """Smallest valid raw frame: one row per month given."""
    n = len(months)
    data = {
        "age": [35] * n, "job": ["technician"] * n, "marital": ["married"] * n,
        "education": ["secondary"] * n, "default": ["no"] * n,
        "balance": [100.0] * n, "housing": ["yes"] * n, "loan": ["no"] * n,
        "contact": ["cellular"] * n, "day": days or [1] * n,
        "month": list(months), "duration": [120] * n, "campaign": [1] * n,
        "pdays": [-1] * n, "previous": [0] * n, "poutcome": ["unknown"] * n,
        "y": y or (["no"] * (n - 1) + ["yes"]),
    }
    return pd.DataFrame(data, columns=EXPECTED_COLUMNS)


@pytest.fixture(scope="session")
def splits():
    train, val, test, manifest = load_splits()
    return train, val, test, manifest


@pytest.fixture(scope="session")
def small():
    # Ten full calendar years, so every month change is forward or a
    # legitimate december rollover.
    months = MONTHS * 10
    return add_target(add_calendar(make_frame(
        months,
        days=list(np.resize(np.arange(1, 29), len(months))),
        y=list(np.resize(["no", "no", "no", "yes"], len(months))))))
