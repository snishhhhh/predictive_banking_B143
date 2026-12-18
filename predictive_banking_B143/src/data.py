"""Load, validate and time-split the UCI Bank Marketing data.

The raw file has no date column. It is ordered by contact date, and the
month column rolls over from dec to jan, so the calendar can be rebuilt by
counting rollovers. Everything downstream depends on that date, so this
module asserts the ordering rather than trusting it.

Run standalone to print the split manifest:
    python src/data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "bank-full.csv"

FIRST_YEAR = 2008
TRAIN_Q, VAL_Q = 0.70, 0.85

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun",
          "jul", "aug", "sep", "oct", "nov", "dec"]

EXPECTED_COLUMNS = [
    "age", "job", "marital", "education", "default", "balance", "housing",
    "loan", "contact", "day", "month", "duration", "campaign", "pdays",
    "previous", "poutcome", "y",
]

# duration is recorded after the call ends, so it cannot exist at scoring
# time. Kept in the frame only so experiments can demonstrate the leak.
LEAK_COLUMNS = ["duration"]

# derived or non-feature columns that must never reach the model
NON_FEATURE_COLUMNS = ["y", "target", "date", "year", "month_num"]


def load_raw(path=RAW_PATH):
    """Read the semicolon-separated raw file."""
    if not Path(path).exists():
        raise FileNotFoundError(f"raw data not found at {path}")
    return pd.read_csv(path, sep=";")


def validate(df):
    """Fail loudly on anything that would silently corrupt the split."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing expected columns: {missing}")

    nulls = int(df[EXPECTED_COLUMNS].isnull().sum().sum())
    if nulls:
        raise ValueError(f"expected no nulls, found {nulls}")

    bad_months = sorted(set(df.month) - set(MONTHS))
    if bad_months:
        raise ValueError(f"unrecognised month values: {bad_months}")

    levels = sorted(set(df.y))
    if levels != ["no", "yes"]:
        raise ValueError(f"expected target levels no/yes, found {levels}")
    return df


def add_calendar(df):
    """Rebuild date by counting dec->jan rollovers, then check ordering."""
    df = df.copy()
    df["month_num"] = df.month.map({m: i + 1 for i, m in enumerate(MONTHS)})

    steps = np.diff(df.month_num.to_numpy())
    backwards = (steps < 0) & (steps != -11)
    if backwards.any():
        raise ValueError(
            f"{int(backwards.sum())} month transitions go backwards without a "
            "dec->jan rollover, so the file is not ordered by date"
        )

    df["year"] = FIRST_YEAR + np.r_[0, np.cumsum(steps < 0)]
    df["date"] = pd.to_datetime(
        dict(year=df.year, month=df.month_num, day=df.day)
    )

    if not df.date.is_monotonic_increasing:
        raise ValueError("reconstructed dates are not non-decreasing")
    return df


def add_target(df):
    """Binary target: 1 means the customer subscribed."""
    df = df.copy()
    df["target"] = (df.y == "yes").astype("int8")
    return df


def feature_columns(df, include_leak=False):
    """Columns the model is allowed to see."""
    drop = set(NON_FEATURE_COLUMNS)
    if not include_leak:
        drop |= set(LEAK_COLUMNS)
    return [c for c in df.columns if c not in drop]


def split_by_time(df, train_q=TRAIN_Q, val_q=VAL_Q):
    """Split on timestamp quantiles so each part holds a fixed share of rows.

    Boundaries are snapped to whole days, so a single day never straddles
    two partitions. That keeps the split reproducible but makes the shares
    approximate rather than exact.
    """
    t1, t2 = df.date.quantile([train_q, val_q]).dt.normalize()
    train = df[df.date <= t1]
    val = df[(df.date > t1) & (df.date <= t2)]
    test = df[df.date > t2]

    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("a partition is empty; check the quantiles")
    return train, val, test


def build_manifest(df, train, val, test):
    """Row counts and base rates. These must reconcile exactly."""
    def describe(name, part):
        return {
            "partition": name,
            "rows": len(part),
            "share_pct": round(len(part) / len(df) * 100, 2),
            "start": str(part.date.min().date()),
            "end": str(part.date.max().date()),
            "positives": int(part.target.sum()),
            "base_rate_pct": round(part.target.mean() * 100, 2),
        }

    parts = [describe(n, p) for n, p in
             [("train", train), ("val", val), ("test", test)]]
    total = sum(p["rows"] for p in parts)
    if total != len(df):
        raise ValueError(f"partitions hold {total} rows, source has {len(df)}")

    return {
        "source_rows": len(df),
        "partition_rows_total": total,
        "reconciles": total == len(df),
        "duplicate_rows": int(df.duplicated(subset=EXPECTED_COLUMNS).sum()),
        "span": {"start": str(df.date.min().date()),
                 "end": str(df.date.max().date()),
                 "months": int(df.date.dt.to_period("M").nunique())},
        "partitions": parts,
    }


def load_splits(path=RAW_PATH):
    """Full pipeline. Returns the three partitions and the manifest."""
    df = add_target(add_calendar(validate(load_raw(path))))
    train, val, test = split_by_time(df)
    return train, val, test, build_manifest(df, train, val, test)


if __name__ == "__main__":
    import json
    train, val, test, manifest = load_splits()
    print(json.dumps(manifest, indent=2))
    print("\nfeature columns:", feature_columns(train))
    print("excluded as leak:", LEAK_COLUMNS)
