import numpy as np
import pytest

from serving.encode import encode_rows, expanded_names
from src.data import add_calendar, add_target
from src.features import FEATURE_SETS, encode_frame, feature_width, fit_spec
from tests.conftest import make_frame


def test_mean_and_scale_match_the_training_partition(small):
    spec = fit_spec(small)
    assert spec["mean"]["day"] == pytest.approx(small.day.mean())
    assert spec["scale"]["day"] == pytest.approx(small.day.std(ddof=0))


def test_a_constant_column_does_not_divide_by_zero(small):
    spec = fit_spec(small)
    assert spec["scale"]["age"] == 1.0        # age is constant in the fixture


def test_vocabulary_is_sorted_and_unique(small):
    spec = fit_spec(small)
    assert spec["vocab"]["month"] == sorted(set(spec["vocab"]["month"]))


def test_vocabulary_comes_only_from_training_rows():
    train = add_target(add_calendar(make_frame(["jan", "feb"])))
    spec = fit_spec(train)
    assert spec["vocab"]["job"] == ["technician"]


def test_encoded_width_matches_the_declared_names(small):
    spec = fit_spec(small)
    X, _ = encode_frame(spec, small)
    assert X.shape[1] == feature_width(spec) == len(expanded_names(spec))


def test_an_unseen_level_encodes_as_zeros_and_is_reported(small):
    spec = fit_spec(small)
    row = small.iloc[0].to_dict()
    row["job"] = "astronaut"
    X, unknown = encode_rows(spec, [row])
    block = [i for i, n in enumerate(expanded_names(spec))
             if n.startswith("job=")]
    assert unknown[0] == ["job"]
    assert np.all(X[0, block] == 0)


def test_a_seen_level_sets_exactly_one_column(small):
    spec = fit_spec(small)
    X, unknown = encode_rows(spec, [small.iloc[0].to_dict()])
    block = [i for i, n in enumerate(expanded_names(spec))
             if n.startswith("job=")]
    assert unknown[0] == []
    assert X[0, block].sum() == 1.0


def test_a_missing_field_is_an_error_not_a_default(small):
    spec = fit_spec(small)
    row = small.iloc[0].to_dict()
    del row["balance"]
    with pytest.raises(KeyError, match="missing fields"):
        encode_rows(spec, [row])


def test_no_calendar_feature_set_drops_day_and_month():
    numeric, categorical = FEATURE_SETS["no_calendar"]
    assert "day" not in numeric and "month" not in categorical


def test_unknown_feature_set_is_rejected(small):
    with pytest.raises(ValueError, match="unknown feature set"):
        fit_spec(small, "nonexistent")


def test_numeric_values_are_standardised(small):
    spec = fit_spec(small)
    X, _ = encode_frame(spec, small)
    day_column = expanded_names(spec).index("day")
    assert X[:, day_column].mean() == pytest.approx(0.0, abs=1e-9)
    assert X[:, day_column].std() == pytest.approx(1.0, abs=1e-9)
