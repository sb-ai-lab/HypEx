"""Pandas compatibility checks that do not require a Spark session."""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from hypex.dataset import Dataset, FeatureRole, GroupingRole


def _dataset():
    frame = pd.DataFrame(
        {"group": pd.Series(["a", "a", "b"], dtype=object), "value": [1, 2, 3]}
    )
    frame.index.name = "row_id"
    return Dataset(data=frame, roles={"group": GroupingRole(), "value": FeatureRole()})


def test_set_index_returns_new_dataset_without_mutating_source():
    source = _dataset()
    original = source.raw_data.copy(deep=True)

    result = source.set_index("group")

    pd.testing.assert_frame_equal(source.raw_data, original)
    assert result.index.tolist() == ["a", "a", "b"]
    assert list(result.columns) == ["value"]


@pytest.mark.parametrize("selector", ["object", object, ["object"], [object]])
def test_object_selector_includes_and_excludes_string_columns(selector):
    source = _dataset()

    assert list(source.select_dtypes(include=selector).columns) == ["group"]
    assert list(source.select_dtypes(exclude=selector).columns) == ["value"]


@pytest.mark.parametrize("use_iterator", [False, True])
def test_reindex_fills_strings_with_numeric_value_and_preserves_index_name(
    use_iterator,
):
    source = _dataset()
    labels = iter([0, 1, 9]) if use_iterator else [0, 1, 9]

    result = source.reindex(labels, fill_value=-1)

    assert result.raw_data.loc[9, "group"] == -1
    assert result.raw_data.loc[9, "value"] == -1
    assert result.index.name == "row_id"
    assert source.raw_data["group"].tolist() == ["a", "a", "b"]


def test_reindex_existing_labels_preserves_string_dtype():
    source = _dataset()

    result = source.reindex([0, 1], fill_value=-1)

    pd.testing.assert_frame_equal(result.raw_data, source.raw_data.iloc[:2])


def test_groupby_apply_receives_grouping_columns():
    result = (
        _dataset()
        .groupby("group")
        .apply(
            lambda part: pd.Series(
                {"group_seen": part["group"].iloc[0], "total": part["value"].sum()}
            )
        )
    )

    frame = result.raw_data.sort_index()
    assert frame["group_seen"].tolist() == ["a", "b"]
    assert frame["total"].tolist() == [3, 3]


@pytest.mark.parametrize(
    "method,expected",
    [
        (None, [1, 0, 3]),
        ("ffill", [1, 1, 3]),
        ("bfill", [1, 3, 3]),
    ],
)
def test_fillna_object_column_no_future_warning(method, expected):
    frame = pd.DataFrame({"value": pd.Series([1, None, 3], dtype=object)})
    source = Dataset(data=frame, roles={"value": FeatureRole()})
    fill_kwargs = {"values": 0} if method is None else {"method": method}

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        backend_result = source.backend_data.fillna(**fill_kwargs)
        dataset_result = source.fillna(**fill_kwargs)

    assert backend_result.data["value"].tolist() == expected
    assert pd.api.types.is_numeric_dtype(backend_result.data["value"])
    assert not dataset_result.raw_data["value"].isna().any()


def test_fillna_object_edge_cases_no_future_warning():
    frame = pd.DataFrame(
        {
            "text": pd.Series(["a", None, "c"], dtype=object),
            "mixed": pd.Series([1, None, "a"], dtype=object),
            "nums": pd.Series([1, None, 3], dtype=object),
        }
    )
    source = Dataset(
        data=frame,
        roles={c: FeatureRole() for c in frame.columns},
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        filled = source.backend_data.fillna(values={"text": "b", "mixed": 0, "nums": 0})
        inplace_result = source.backend_data.fillna(
            values={"text": "b", "mixed": 0, "nums": 0}, inplace=True
        )

    assert filled.data["text"].tolist() == ["a", "b", "c"]
    assert filled.data["mixed"].tolist() == [1, 0, "a"]
    assert filled.data["nums"].tolist() == [1, 0, 3]
    assert pd.api.types.is_numeric_dtype(filled.data["nums"])
    assert inplace_result is None
    assert not source.backend_data.data.isna().any().any()


def test_fillna_invalid_method_raises():
    source = _dataset()
    with pytest.raises(ValueError, match="Wrong fill method"):
        source.fillna(method="invalid")
