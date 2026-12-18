import numpy as np
import pytest

from src import metrics as M

Y = np.array([1, 0, 1, 0, 1, 0, 0, 0, 0, 0])              # base rate 0.3
P = np.array([.9, .8, .7, .6, .5, .4, .3, .2, .1, .0])


def test_base_rate_is_the_share_of_positives():
    assert M.base_rate(Y) == pytest.approx(0.3)


def test_lift_is_pr_auc_over_the_base_rate():
    assert M.lift(Y, P) == pytest.approx(M.pr_auc(Y, P) / 0.3)


def test_confusion_counts_are_hand_checkable():
    c = M.confusion(Y, P, 0.55)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (2, 2, 1, 5)
    assert c["contacted"] == 4


def test_confusion_names_both_denominators():
    c = M.confusion(Y, P, 0.55)
    assert "contacted" in c["precision_denominator"]
    assert "subscribers" in c["recall_denominator"]


def test_profit_is_revenue_minus_spend():
    # 2 subscribers at 200 each, 4 calls at 2 each
    assert M.profit(Y, P, 0.55, 2, 200)["profit"] == 2 * 200 - 4 * 2


def test_decile_gain_captures_every_positive_by_the_last_bin():
    rows = M.decile_gain(Y, P, n_bins=5)
    assert rows[-1]["pct_of_all_positives"] == 100.0
    assert rows[-1]["cumulative_positives"] == int(Y.sum())


def test_decile_gain_is_cumulative():
    rows = M.decile_gain(Y, P, n_bins=5)
    counts = [r["cumulative_positives"] for r in rows]
    assert counts == sorted(counts)


def test_threshold_sweep_recall_never_increases_with_the_threshold():
    rows = M.threshold_sweep(Y, P, 2, 200)
    recalls = [r["recall"] for r in rows]
    assert all(a >= b for a, b in zip(recalls, recalls[1:], strict=False))


def test_break_even_threshold_is_the_cost_ratio():
    out = M.best_threshold_by_profit(Y, P, 2, 200)
    assert out["break_even_threshold"] == pytest.approx(0.01)


def test_mcnemar_counts_only_discordant_pairs():
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    a = np.array([1, 0, 0, 0, 1, 1, 0, 1])      # wrong on rows 1 and 7
    b = np.array([1, 1, 1, 0, 0, 1, 0, 0])      # wrong on rows 2 and 4
    out = M.mcnemar(y, a, b)
    assert (out["n01"], out["n10"]) == (2, 2)
    assert out["discordant"] == 4
    assert out["method"] == "exact binomial"


def test_mcnemar_uses_the_exact_test_when_discordant_pairs_are_few():
    y = np.zeros(30, dtype=int)
    a = np.zeros(30, dtype=int)
    b = np.zeros(30, dtype=int)
    b[:3] = 1                                    # 3 discordant pairs
    assert M.mcnemar(y, a, b)["method"] == "exact binomial"


def test_mcnemar_switches_to_chi_square_when_there_are_many():
    y = np.zeros(200, dtype=int)
    a = np.zeros(200, dtype=int)
    b = np.zeros(200, dtype=int)
    b[:40] = 1
    out = M.mcnemar(y, a, b)
    assert out["method"].startswith("chi-square")
    assert out["statistic"] is not None


def test_mcnemar_reports_when_models_never_disagree():
    y = np.array([1, 0, 1, 0])
    out = M.mcnemar(y, y, y)
    assert out["discordant"] == 0 and out["p_value"] == 1.0


def test_mcnemar_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="lengths differ"):
        M.mcnemar(np.array([1, 0]), np.array([1]), np.array([0, 1]))


def test_mcnemar_rejects_non_binary_input():
    with pytest.raises(ValueError, match="binary"):
        M.mcnemar(np.array([1, 0]), np.array([0.5, 0.5]), np.array([1, 0]))


def test_bootstrap_is_deterministic_for_a_given_seed():
    a = M.paired_bootstrap_lift_diff(Y, P, P[::-1], n_boot=200, seed=7)
    b = M.paired_bootstrap_lift_diff(Y, P, P[::-1], n_boot=200, seed=7)
    assert a == b


def test_bootstrap_interval_brackets_the_observed_difference():
    out = M.paired_bootstrap_lift_diff(Y, P, P[::-1], n_boot=500, seed=1)
    assert out["ci_low"] <= out["observed_diff"] <= out["ci_high"]


def test_bootstrap_of_a_model_against_itself_contains_zero():
    out = M.paired_bootstrap_lift_diff(Y, P, P, n_boot=300, seed=2)
    assert out["observed_diff"] == 0.0
    assert not out["excludes_zero"]


def test_metrics_reject_empty_input():
    with pytest.raises(ValueError, match="empty input"):
        M.mcnemar(np.array([]), np.array([]), np.array([]))
