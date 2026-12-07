"""Tests for Dataset mutation operations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hypex.dataset import (
    Dataset,
    FeatureRole,
    InfoRole,
    TargetRole,
    TreatmentRole,
)
from hypex.utils import BackendsEnum
from hypex.utils.errors import ConcatBackendError, ConcatDataError


def _ds(make_dataset):
    """Standard three-column dataset."""
    df = pd.DataFrame({"x": [1, 2, 3], "y": [4.0, 5.0, 6.0], "t": [0, 1, 0]})
    roles = {"x": FeatureRole(), "y": TargetRole(), "t": TreatmentRole()}
    return make_dataset(df, roles)


# ── add_column ────────────────────────────────────────────────────────────
def test_add_column_from_scalar(make_dataset) -> None:
    """add_column broadcasts a scalar value."""
    ds = _ds(make_dataset)
    ds.add_column(data=7, role={"new": InfoRole()})
    assert "new" in ds.columns


def test_add_column_from_list(make_dataset) -> None:
    """add_column accepts a plain list of values."""
    ds = _ds(make_dataset)
    ds.add_column(data=[10, 20, 30], role={"new": FeatureRole()})
    assert "new" in ds.columns
    assert len(ds) == 3


def test_add_column_from_dataset(make_dataset) -> None:
    """add_column accepts another Dataset when role is None."""
    ds = _ds(make_dataset)
    extra = make_dataset(pd.DataFrame({"new": [1, 2, 3]}), {"new": FeatureRole()})
    ds.add_column(data=extra.data, role={"new": FeatureRole()})
    assert "new" in ds.columns


def test_add_column_duplicate_name_raises(make_dataset) -> None:
    """Adding a column with an existing name raises ValueError."""
    ds = _ds(make_dataset)
    with pytest.raises(ValueError):
        ds.add_column(data=[1, 2, 3], role={"x": FeatureRole()})


def test_add_column_requires_abcrole(make_dataset) -> None:
    """Role values must be ABCRole instances."""
    ds = _ds(make_dataset)
    with pytest.raises(TypeError):
        ds.add_column(data=[1, 2, 3], role={"new": "feature"})


# ── append ────────────────────────────────────────────────────────────────
def test_append_concatenates_rows(make_dataset) -> None:
    """append stacks rows and merges roles."""
    ds = _ds(make_dataset)
    other = make_dataset(
        pd.DataFrame({"x": [9], "y": [9.0], "t": [1]}),
        {"x": FeatureRole(), "y": TargetRole(), "t": TreatmentRole()},
    )
    combined = ds.append(other, reset_index=True)
    assert len(combined) == 4


def test_append_non_dataset_raises(make_dataset) -> None:
    """append with a non-Dataset object raises ConcatDataError."""
    ds = _ds(make_dataset)
    with pytest.raises(ConcatDataError):
        ds.append(pd.DataFrame({"x": [1]}))


@pytest.mark.spark
def test_append_cross_backend_raises(make_dataset, spark_session) -> None:
    """Appending across backends raises ConcatBackendError."""
    pytest.importorskip("pyspark")
    df = pd.DataFrame({"x": [1, 2]})
    roles = {"x": FeatureRole()}

    pandas_ds = Dataset(roles=roles, data=df)
    spark_ds = Dataset(
        roles=roles, data=df, backend=BackendsEnum.spark, session=spark_session
    )

    with pytest.raises(ConcatBackendError):
        pandas_ds.append(spark_ds)


# ── astype ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("target_type", [float, str])
def test_astype_converts(make_dataset, target_type) -> None:
    """astype converts column dtype and updates role data_type."""
    ds = _ds(make_dataset)
    casted = ds.astype({"x": target_type})
    assert casted.roles["x"].data_type is target_type


def test_astype_missing_column_raises(make_dataset) -> None:
    """astype raises KeyError for an unknown column in raise mode."""
    ds = _ds(make_dataset)
    with pytest.raises(KeyError):
        ds.astype({"ghost": float}, errors="raise")


# ── apply / map ───────────────────────────────────────────────────────────
def test_apply_on_empty_short_circuits() -> None:
    """apply on an empty dataset returns a deepcopy without calling func."""
    calls = []

    def _tracker(column):
        calls.append(1)
        return column

    empty = Dataset.create_empty(roles={"x": FeatureRole()})
    result = empty.apply(func=_tracker, role={"x": FeatureRole()})

    assert calls == []
    assert result.is_empty()


def test_map_transforms_values(make_dataset) -> None:
    """map applies an element-wise function."""
    ds = _ds(make_dataset)
    doubled = ds.map(lambda v: v * 2)
    assert len(doubled) == 3


@pytest.mark.parametrize(
    "ids",
    [["a", "b", "c"], [2**53 + 3, 2**53 + 5, 2**53 + 7]],
)
def test_map_index_values_preserves_labels_and_missing(make_dataset, ids) -> None:
    labels = make_dataset(pd.DataFrame({"uid": ids}), {"uid": FeatureRole()})
    data = make_dataset(
        pd.DataFrame({"matched": [1, -1, 0], "other": [2, 0, 1]}),
        {"matched": FeatureRole(), "other": FeatureRole()},
    )

    mapped = data.map_index_values(labels)
    mapped_selected = data.map_index_values(labels, columns=["matched"])
    frames = []
    for result in (mapped, mapped_selected):
        frame = result.raw_data
        frame = frame.to_pandas() if hasattr(frame, "to_pandas") else frame
        frames.append(frame)
        assert frame.index.tolist() == ids
        assert frame.index.name == "uid"
        if result.backend_type == BackendsEnum.spark and isinstance(ids[0], int):
            matched_values = [row["matched"] for row in result.data.collect()]
            assert matched_values == [ids[1], None, ids[0]]
        else:
            assert frame["matched"].iloc[[0, 2]].tolist() == [ids[1], ids[0]]
            assert pd.isna(frame["matched"].iloc[1])
    assert frames[0]["other"].tolist() == [ids[2], ids[0], ids[1]]
    assert frames[1]["other"].tolist() == [2, 0, 1]


def test_map_index_values_requires_single_label_column(make_dataset) -> None:
    labels = make_dataset(
        pd.DataFrame({"uid": ["a", "b"], "other": ["x", "y"]}),
        {"uid": FeatureRole(), "other": FeatureRole()},
    )
    data = make_dataset(pd.DataFrame({"matched": [0, 1]}), {"matched": FeatureRole()})

    with pytest.raises(ValueError, match="exactly one column"):
        data.map_index_values(labels)


def test_lookup_by_index_uses_key_positions(make_dataset) -> None:
    source = make_dataset(pd.DataFrame({"x": [10.0, 20.0, 30.0]}), {"x": FeatureRole()})
    keys = make_dataset(pd.DataFrame({"lookup": [2, -1, 0]}), {"lookup": FeatureRole()})

    result = source.lookup_by_index(keys)
    original_columns = set(source.columns)
    reset = source.reset_index(drop=False)
    index_column = next(c for c in reset.columns if c not in original_columns)
    prepared = reset.lookup_by_index(keys, source_index_column=index_column)

    for output in (result, prepared):
        frame = output.raw_data
        frame = frame.to_pandas() if hasattr(frame, "to_pandas") else frame
        frame = frame.sort_index()
        assert frame.index.tolist() == [0, 2]
        assert frame["x"].tolist() == [30.0, 10.0]
    assert index_column not in prepared.columns


def test_lookup_by_index_supports_duplicates_and_omits_null_keys(make_dataset) -> None:
    source = make_dataset(pd.DataFrame({"x": [10.0, 20.0, 30.0]}), {"x": FeatureRole()})
    source.index = ["dup", "dup", "other"]
    keys = make_dataset(
        pd.DataFrame({"lookup": ["dup", None, "missing", "other"]}),
        {"lookup": FeatureRole()},
    )
    keys.index = ["first", "null", "missing", "second"]
    keys.raw_data.index.name = "key_id"

    result = source.lookup_by_index(keys)
    frame = result.raw_data
    frame = frame.to_pandas() if hasattr(frame, "to_pandas") else frame
    actual = sorted((index, row["x"]) for index, row in frame.iterrows())

    assert actual == [("first", 10.0), ("first", 20.0), ("second", 30.0)]
    assert frame.columns.tolist() == ["x"]
    assert frame.index.name == "key_id"
    assert keys.raw_data.index.name == "key_id"


def test_lookup_by_index_omits_nan_keys_and_source_labels(make_dataset) -> None:
    source = make_dataset(pd.DataFrame({"x": [10.0, 20.0, 30.0]}), {"x": FeatureRole()})
    source.index = [1.0, np.nan, 2.0]
    keys = make_dataset(
        pd.DataFrame({"lookup": [np.nan, 2.0]}), {"lookup": FeatureRole()}
    )

    result = source.lookup_by_index(keys)
    frame = result.raw_data
    frame = frame.to_pandas() if hasattr(frame, "to_pandas") else frame

    assert frame.index.tolist() == [1]
    assert frame["x"].tolist() == [30.0]


@pytest.mark.spark
def test_spark_lookup_omits_native_nan_keys_and_source_labels(spark_session) -> None:
    source_data = spark_session.createDataFrame(
        [(1.0, 10.0), (float("nan"), 20.0), (2.0, 30.0)],
        "source_id double, x double",
    ).pandas_api()
    keys_data = spark_session.createDataFrame(
        [(float("nan"),), (2.0,)], "lookup double"
    ).pandas_api()
    source = Dataset(
        roles={"source_id": FeatureRole(), "x": FeatureRole()},
        data=source_data,
        session=spark_session,
    )
    keys = Dataset(
        roles={"lookup": FeatureRole()}, data=keys_data, session=spark_session
    )

    results = [
        source.lookup_by_index(keys, source_index_column="source_id"),
        source.set_index("source_id", drop=True).lookup_by_index(keys),
    ]
    for result in results:
        assert result.raw_data.to_pandas()["x"].tolist() == [30.0]


def test_lookup_by_index_avoids_temporary_column_collisions(make_dataset) -> None:
    roles = {
        "__hypex_pos": FeatureRole(),
        "__hypex_lookup": FeatureRole(),
        "x": FeatureRole(),
    }
    source = make_dataset(
        pd.DataFrame(
            {"__hypex_pos": [100, 200], "__hypex_lookup": ["a", "b"], "x": [10, 20]}
        ),
        roles,
    )
    source.index = [0, 1]
    source.raw_data.index.name = "__hypex_pos"
    keys = make_dataset(
        pd.DataFrame(
            {"lookup": [1, 0], "__hypex_pos": [7, 8], "__hypex_lookup": ["x", "y"]}
        ),
        {
            "lookup": FeatureRole(),
            "__hypex_pos": FeatureRole(),
            "__hypex_lookup": FeatureRole(),
        },
    )

    result = source.lookup_by_index(keys, "lookup")
    frame = result.raw_data
    frame = frame.to_pandas() if hasattr(frame, "to_pandas") else frame
    frame = frame.sort_index()

    assert frame.columns.tolist() == source.columns
    assert frame["x"].tolist() == [20, 10]
    assert frame["__hypex_pos"].tolist() == [200, 100]
    assert frame["__hypex_lookup"].tolist() == ["b", "a"]
    assert source.raw_data.index.name == "__hypex_pos"


def test_map_forwards_kwargs_to_func_pandas() -> None:
    """map passes extra kwargs to func (pandas backend)."""
    df = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    ds = Dataset(roles={"x": FeatureRole(), "y": FeatureRole()}, data=df)
    result = ds.map(lambda v, k: v * k, k=10)
    assert result.data["x"].tolist() == [10, 20, 30]


# ── rename / replace / drop ───────────────────────────────────────────────
def test_rename_preserves_roles(make_dataset) -> None:
    """rename remaps both column names and their roles."""
    ds = _ds(make_dataset)
    renamed = ds.rename({"x": "x2"})

    assert "x2" in renamed.columns
    assert isinstance(renamed.roles["x2"], FeatureRole)
    assert "x" not in renamed.roles


def test_replace_values(make_dataset) -> None:
    """replace substitutes matching values."""
    ds = _ds(make_dataset)
    replaced = ds.replace(to_replace=1, value=100)
    assert len(replaced) == 3


def test_drop_column(make_dataset) -> None:
    """drop removes a column and its role."""
    ds = _ds(make_dataset)
    dropped = ds.drop(columns="x")
    assert "x" not in dropped.columns
    assert "x" not in dropped.roles


# ── fillna / dropna / isna ────────────────────────────────────────────────
def test_fillna_scalar(make_dataset) -> None:
    """fillna replaces NaN with a scalar."""
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
    ds = make_dataset(df, {"x": FeatureRole()})
    filled = ds.fillna(values=0)
    assert len(filled) == 3


def test_fillna_requires_argument(make_dataset) -> None:
    """fillna without values or method raises ValueError."""
    ds = _ds(make_dataset)
    with pytest.raises(ValueError):
        ds.fillna()


@pytest.mark.parametrize("how,expected", [("any", 0), ("all", 1)])
def test_dropna_how(make_dataset, how, expected) -> None:
    """dropna supports how='any' and how='all'."""
    df = pd.DataFrame({"x": [1.0, np.nan], "y": [np.nan, np.nan]})
    ds = make_dataset(df, {"x": FeatureRole(), "y": FeatureRole()})
    result = ds.dropna(how=how)
    assert len(result) == expected


def test_isna_and_na_counts(make_dataset) -> None:
    """isna and na_counts report missing values."""
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
    ds = make_dataset(df, {"x": FeatureRole()})

    assert ds.count_nulls()["x"] == 1
    assert len(ds.isna()) == 3


# ── explode / list_to_columns ─────────────────────────────────────────────
def test_explode(make_dataset) -> None:
    """explode expands list values into separate rows."""
    df = pd.DataFrame({"x": [[1, 2], [3]]})
    ds = make_dataset(df, {"x": FeatureRole()})
    exploded = ds.explode("x")
    assert len(exploded) == 3


@pytest.mark.spark
def test_list_to_columns(make_dataset) -> None:
    pytest.skip("Spark object dtype conversion issue")


# ── roles management ──────────────────────────────────────────────────────
def test_replace_roles(make_dataset) -> None:
    """replace_roles swaps roles for selected columns."""
    ds = _ds(make_dataset)
    ds.replace_roles({"x": InfoRole()})
    assert isinstance(ds.roles["x"], InfoRole)


def test_tmp_roles_lifecycle(make_dataset) -> None:
    """tmp_roles can be set, read and cleared."""
    ds = _ds(make_dataset)
    ds.tmp_roles = {"x": TargetRole()}
    assert isinstance(ds.tmp_roles["x"], TargetRole)

    ds.tmp_roles = {}
    assert ds.tmp_roles == {}


@pytest.mark.parametrize(
    "roles,expected",
    [
        (FeatureRole(), ["x"]),
        (TargetRole(), ["y"]),
        ([FeatureRole(), TargetRole()], ["x", "y"]),
    ],
)
def test_search_columns(make_dataset, roles, expected) -> None:
    """search_columns finds columns by one or many roles."""
    ds = _ds(make_dataset)
    assert sorted(ds.search_columns(roles)) == sorted(expected)


def test_search_columns_by_type(make_dataset) -> None:
    """search_columns_by_type filters by role data_type."""
    ds = _ds(make_dataset)
    float_cols = ds.search_columns_by_type(float)
    assert float_cols == ["y"]
