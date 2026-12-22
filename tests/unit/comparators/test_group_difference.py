"""Tests for GroupDifference math (difference, percentage, CI)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from hypex import ABTest
from hypex.comparators import GroupDifference
from hypex.dataset import ExperimentData, TreatmentRole

from ._utils import (
    TREAT_TARGET_ROLES,
    build_dataset,
    result_frame,
    three_groups_df,
    to_pandas,
)

TOL = 1e-6
Z_95 = norm.ppf(0.975)


def _stats(mean, var, count):
    return {"mean": mean, "var": var, "count": count}


def test_inner_function_exact_formula() -> None:
    base, comp = _stats(10.0, 4.0, 100), _stats(12.0, 9.0, 50)
    res = GroupDifference._inner_function(base, comp)

    se = math.sqrt(4.0 / 100 + 9.0 / 50)
    assert res["control mean"] == 10.0
    assert res["test mean"] == 12.0
    assert res["difference"] == pytest.approx(2.0, abs=TOL)
    assert res["difference %"] == pytest.approx(20.0, abs=TOL)
    assert res["ci lower"] == pytest.approx(2.0 - Z_95 * se, abs=TOL)
    assert res["ci upper"] == pytest.approx(2.0 + Z_95 * se, abs=TOL)


def test_inner_function_negative_difference() -> None:
    res = GroupDifference._inner_function(_stats(10.0, 1.0, 10), _stats(5.0, 1.0, 10))
    assert res["difference"] == pytest.approx(-5.0, abs=TOL)
    assert res["difference %"] == pytest.approx(-50.0, abs=TOL)


def test_inner_function_zero_control_mean_has_no_percentage() -> None:
    res = GroupDifference._inner_function(_stats(0.0, 1.0, 10), _stats(3.0, 1.0, 10))
    assert res["difference"] == 3.0
    assert res["difference %"] is None
    assert res["ci lower"] is not None


@pytest.mark.parametrize("count", [0, 1])
def test_inner_function_small_sample_has_no_ci(count) -> None:
    res = GroupDifference._inner_function(_stats(1.0, 1.0, count), _stats(2.0, 1.0, 10))
    assert res["difference"] == 1.0
    assert res["ci lower"] is None and res["ci upper"] is None


def test_inner_function_missing_means_returns_none_difference() -> None:
    res = GroupDifference._inner_function({"mean": None}, _stats(2.0, 1.0, 10))
    assert res["difference"] is None
    assert res["difference %"] is None


def test_inner_function_ci_contains_difference() -> None:
    res = GroupDifference._inner_function(_stats(1.0, 2.0, 30), _stats(3.0, 2.0, 30))
    assert res["ci lower"] < res["difference"] < res["ci upper"]


def test_required_stats_and_search_types() -> None:
    assert GroupDifference.REQUIRED_STATS == ["mean", "var", "count"]
    assert set(GroupDifference().search_types) >= {int, float}


def test_execute_matches_numpy(backend, spark_session) -> None:
    df = three_groups_df()
    ds = build_dataset(df, TREAT_TARGET_ROLES, backend, spark_session)
    ex = GroupDifference(grouping_role=TreatmentRole())
    out = ex.execute(ExperimentData(ds))
    table = result_frame(out, ex).sort_index()

    ctrl = df.y[df.g == "a"]
    for group in ("b", "c"):
        test = df.y[df.g == group]
        row = table.loc[f"{group}┆y"]
        diff = test.mean() - ctrl.mean()
        se = math.sqrt(ctrl.var() / len(ctrl) + test.var() / len(test))
        assert row["control mean"] == pytest.approx(ctrl.mean(), abs=TOL)
        assert row["test mean"] == pytest.approx(test.mean(), abs=TOL)
        assert row["difference"] == pytest.approx(diff, abs=TOL)
        assert row["difference %"] == pytest.approx(
            (test.mean() / ctrl.mean() - 1) * 100, abs=1e-4
        )
        assert row["ci lower"] == pytest.approx(diff - Z_95 * se, abs=TOL)
        assert row["ci upper"] == pytest.approx(diff + Z_95 * se, abs=TOL)


def test_execute_stores_stats_table(backend, spark_session) -> None:
    ds = build_dataset(three_groups_df(), TREAT_TARGET_ROLES, backend, spark_session)
    ex = GroupDifference(grouping_role=TreatmentRole())
    out = ex.execute(ExperimentData(ds))
    stats_ids = [
        k for k in out.analysis_tables if k.startswith(ex.id) and k.endswith("stats")
    ]
    assert len(stats_ids) == 1


def test_calc_with_group_col_stats() -> None:
    stats = {
        "a": {"y": _stats(1.0, 1.0, 10)},
        "b": {"y": _stats(2.0, 1.0, 10)},
    }
    result = GroupDifference.calc(group_col_stats=stats)
    assert len(result) == 1
    assert float(to_val(result[0], "difference")) == pytest.approx(1.0, abs=TOL)


def to_val(ds, column):
    return to_pandas(ds)[column].iloc[0]


def test_calc_single_group_returns_empty() -> None:
    assert GroupDifference.calc(group_col_stats={"a": {"y": _stats(1.0, 1.0, 5)}}) == []


def test_calc_requires_data_or_stats() -> None:
    with pytest.raises(ValueError):
        GroupDifference.calc()


def test_constant_groups_zero_difference() -> None:
    res = GroupDifference._inner_function(_stats(5.0, 0.0, 10), _stats(5.0, 0.0, 10))
    assert res["difference"] == 0.0
    assert res["ci lower"] == res["ci upper"] == 0.0
    assert np.isfinite(res["ci lower"])


# ---------------------------------------------------------------------------
# confidence_level
# ---------------------------------------------------------------------------
INVALID_LEVELS = [0, 1, -0.5, 1.5, 95, float("nan")]


def _group_difference(shell: ABTest) -> GroupDifference:
    """Return the GroupDifference that ABTest puts in its pipeline."""
    (found,) = [
        inner
        for executor in shell.experiment.executors
        for inner in getattr(executor, "executors", [])
        if isinstance(inner, GroupDifference)
    ]
    return found


@pytest.mark.parametrize("level", [0.90, 0.95, 0.99])
def test_ci_bounds_match_scipy(level) -> None:
    res = GroupDifference._inner_function(
        _stats(10.0, 4.0, 100), _stats(12.0, 9.0, 50), confidence_level=level
    )
    se = math.sqrt(4.0 / 100 + 9.0 / 50)
    lower, upper = norm.interval(level, loc=2.0, scale=se)
    assert res["ci lower"] == pytest.approx(lower, abs=TOL)
    assert res["ci upper"] == pytest.approx(upper, abs=TOL)


def test_higher_confidence_level_gives_wider_ci() -> None:
    widths = []
    for level in (0.90, 0.95, 0.99):
        res = GroupDifference._inner_function(
            _stats(1.0, 2.0, 30), _stats(3.0, 2.0, 30), confidence_level=level
        )
        widths.append(res["ci upper"] - res["ci lower"])
    assert widths[0] < widths[1] < widths[2]


@pytest.mark.parametrize("level", [0.90, 0.95, 0.99])
def test_execute_uses_confidence_level(level, backend, spark_session) -> None:
    df = three_groups_df()
    ds = build_dataset(df, TREAT_TARGET_ROLES, backend, spark_session)
    ex = GroupDifference(grouping_role=TreatmentRole(), confidence_level=level)
    table = result_frame(ex.execute(ExperimentData(ds)), ex)

    ctrl, test = df.y[df.g == "a"], df.y[df.g == "b"]
    se = math.sqrt(ctrl.var() / len(ctrl) + test.var() / len(test))
    lower, upper = norm.interval(level, loc=test.mean() - ctrl.mean(), scale=se)
    assert table.loc["b┆y", "ci lower"] == pytest.approx(lower, abs=TOL)
    assert table.loc["b┆y", "ci upper"] == pytest.approx(upper, abs=TOL)


@pytest.mark.parametrize("level", INVALID_LEVELS)
def test_invalid_confidence_level_is_rejected(level) -> None:
    stats = {"a": {"y": _stats(1.0, 1.0, 10)}, "b": {"y": _stats(2.0, 1.0, 10)}}
    message = "confidence_level must be strictly between 0 and 1"
    with pytest.raises(ValueError, match=message):
        GroupDifference(confidence_level=level)
    with pytest.raises(ValueError, match=message):
        GroupDifference().set_params({"confidence_level": level})
    with pytest.raises(ValueError, match=message):
        GroupDifference.calc(group_col_stats=stats, confidence_level=level)
    with pytest.raises(ValueError, match=message):
        ABTest(confidence_level=level)


def test_confidence_level_is_part_of_id() -> None:
    ids = {GroupDifference(confidence_level=cl).id for cl in (0.90, 0.95, 0.99)}
    assert len(ids) == 3
    assert GroupDifference(confidence_level=0.95).id == GroupDifference().id
    assert GroupDifference().params_hash == ""


@pytest.mark.parametrize("level", [0.90, 0.95, 0.99])
def test_build_from_id_restores_confidence_level(level) -> None:
    original = GroupDifference(confidence_level=level)
    rebuilt = GroupDifference.build_from_id(original.id)
    assert rebuilt.confidence_level == level
    assert rebuilt.id == original.id


def test_set_params_updates_ci_and_id() -> None:
    ex = GroupDifference(grouping_role=TreatmentRole())
    ex.set_params({GroupDifference: {"confidence_level": 0.99}})
    expected = GroupDifference(grouping_role=TreatmentRole(), confidence_level=0.99)
    assert ex.id == expected.id

    ds = build_dataset(three_groups_df(), TREAT_TARGET_ROLES)
    actual_table = result_frame(ex.execute(ExperimentData(ds)), ex)
    expected_table = result_frame(expected.execute(ExperimentData(ds)), expected)
    assert actual_table.equals(expected_table)


def test_abtest_passes_confidence_level_to_group_difference() -> None:
    assert _group_difference(ABTest()).confidence_level == 0.95
    assert _group_difference(ABTest(confidence_level=0.99)).confidence_level == 0.99


def test_abtest_reports_ci_for_confidence_level(backend, spark_session) -> None:
    df = three_groups_df()
    ds = build_dataset(df, TREAT_TARGET_ROLES, backend, spark_session)
    resume = to_pandas(ABTest(confidence_level=0.99).execute(ds).resume)
    row = resume[resume["group"].astype(str) == "b"].iloc[0]

    ctrl, test = df.y[df.g == "a"], df.y[df.g == "b"]
    se = math.sqrt(ctrl.var() / len(ctrl) + test.var() / len(test))
    lower, upper = norm.interval(0.99, loc=test.mean() - ctrl.mean(), scale=se)
    assert float(row["ci lower"]) == pytest.approx(lower, abs=TOL)
    assert float(row["ci upper"]) == pytest.approx(upper, abs=TOL)
