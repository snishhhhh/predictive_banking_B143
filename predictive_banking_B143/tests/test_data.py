import pandas as pd
import pytest

from src.data import (
    EXPECTED_COLUMNS,
    LEAK_COLUMNS,
    add_calendar,
    add_target,
    build_manifest,
    feature_columns,
    split_by_time,
    validate,
)
from tests.conftest import make_frame


def test_validate_accepts_a_well_formed_frame():
    assert validate(make_frame(["jan", "feb"])) is not None


def test_validate_rejects_a_missing_column():
    df = make_frame(["jan", "feb"]).drop(columns=["poutcome"])
    with pytest.raises(ValueError, match="missing expected columns"):
        validate(df)


def test_validate_rejects_nulls():
    df = make_frame(["jan", "feb"])
    df.loc[0, "age"] = None
    with pytest.raises(ValueError, match="no nulls"):
        validate(df)


def test_validate_rejects_an_unknown_month():
    df = make_frame(["jan", "smarch"])
    with pytest.raises(ValueError, match="unrecognised month"):
        validate(df)


def test_validate_rejects_unexpected_target_levels():
    df = make_frame(["jan", "feb"], y=["no", "maybe"])
    with pytest.raises(ValueError, match="target levels"):
        validate(df)


def test_calendar_increments_the_year_on_a_december_rollover():
    df = add_calendar(make_frame(["nov", "dec", "jan", "feb"]))
    assert df.year.tolist() == [2008, 2008, 2009, 2009]


def test_calendar_rejects_a_file_that_is_not_ordered_by_date():
    with pytest.raises(ValueError, match="not ordered by date"):
        add_calendar(make_frame(["jun", "mar"]))


def test_calendar_on_the_real_file_is_monotonic(splits):
    train, val, test, _ = splits
    whole = pd.concat([train, val, test])
    assert whole.date.is_monotonic_increasing


def test_real_file_spans_the_published_window(splits):
    train, _, test, _ = splits
    assert str(train.date.min().date()) == "2008-05-05"
    assert str(test.date.max().date()) == "2010-11-17"


def test_duration_is_excluded_from_features_by_default(small):
    assert "duration" not in feature_columns(small)
    assert LEAK_COLUMNS == ["duration"]


def test_duration_is_available_when_explicitly_requested(small):
    assert "duration" in feature_columns(small, include_leak=True)


def test_target_is_binary(small):
    assert set(small.target.unique()) <= {0, 1}


def test_partitions_are_ordered_in_time(splits):
    train, val, test, _ = splits
    assert train.date.max() < val.date.min()
    assert val.date.max() < test.date.min()


def test_partitions_reconcile_with_the_source(splits):
    train, val, test, manifest = splits
    assert manifest["reconciles"]
    assert len(train) + len(val) + len(test) == manifest["source_rows"]


def test_manifest_rejects_partitions_that_lose_rows(small):
    train, val, test = split_by_time(small)
    with pytest.raises(ValueError, match="partitions hold"):
        build_manifest(small, train.iloc[:-1], val, test)


def test_split_rejects_degenerate_quantiles(small):
    with pytest.raises(ValueError, match="partition is empty"):
        split_by_time(small, train_q=1.0, val_q=1.0)


def test_target_column_matches_the_raw_label(small):
    assert (small.target == (small.y == "yes").astype(int)).all()


def test_expected_columns_are_the_published_seventeen():
    assert len(EXPECTED_COLUMNS) == 17
    assert EXPECTED_COLUMNS[-1] == "y"


def test_add_target_does_not_mutate_its_input():
    df = add_calendar(make_frame(["jan", "feb"]))
    add_target(df)
    assert "target" not in df.columns
