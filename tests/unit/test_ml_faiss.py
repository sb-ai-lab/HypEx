"""Tests for FaissNearestNeighbors and the Pandas/Spark FAISS extensions."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from hypex.dataset import (
    AdditionalMatchingRole,
    Dataset,
    ExperimentData,
    FeatureRole,
    TreatmentRole,
)
from hypex.extensions import FaissExtension, PandasFaissExtension, SparkFaissExtension
from hypex.ml import FaissNearestNeighbors
from hypex.utils import BackendsEnum
from hypex.utils.errors import AbstractMethodError, PairsNotFoundError


def _points(
    n: int = 30, seed: int = 0, offset: float = 0.0, start: int = 0
) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    return pd.DataFrame(
        rng.normal(offset, 1, (n, 2)),
        columns=["f1", "f2"],
        index=range(start, start + n),
    )


def _ds(df: pd.DataFrame, backend=BackendsEnum.pandas, session=None) -> Dataset:
    return Dataset(
        roles={"f1": FeatureRole(), "f2": FeatureRole()},
        data=df.copy(),
        backend=backend,
        session=session if backend == BackendsEnum.spark else None,
    )


def _pdf(ds) -> pd.DataFrame:
    data = ds.backend_data.data
    return data.to_pandas() if hasattr(data, "to_pandas") else data


def _brute_force(control: pd.DataFrame, test: pd.DataFrame, k: int) -> np.ndarray:
    """Row i -> index labels of the k closest control rows (L2)."""
    c, t = control.to_numpy(), test.to_numpy()
    dist = ((t[:, None, :] - c[None, :, :]) ** 2).sum(-1)
    order = np.argsort(dist, axis=1)[:, :k]
    return control.index.to_numpy()[order]


@pytest.fixture
def control() -> pd.DataFrame:
    return _points(40, seed=0)


@pytest.fixture
def test_df() -> pd.DataFrame:
    return _points(25, seed=1, offset=0.3, start=100)


# ---------------------------------------------------------------------------
# PandasFaissExtension
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3])
def test_pandas_extension_matches_brute_force(control, test_df, k) -> None:
    result = PandasFaissExtension(n_neighbors=k).calc(_ds(control), _ds(test_df))
    found = _pdf(result)
    assert list(found.index) == list(test_df.index)
    expected = _brute_force(control, test_df, k)
    if k == 1:
        assert found.iloc[:, 0].tolist() == expected[:, 0].tolist()
    else:
        for row_found, row_expected in zip(found.to_numpy(), expected):
            assert set(row_found) == set(row_expected)


def test_pandas_extension_returns_global_control_index_labels() -> None:
    control = _points(10, seed=0, start=500)
    test = _points(5, seed=1, start=0)
    found = _pdf(PandasFaissExtension().calc(_ds(control), _ds(test)))
    assert set(found.iloc[:, 0]) <= set(control.index)


def test_pandas_extension_exact_duplicate_is_nearest() -> None:
    control = pd.DataFrame(
        {"f1": [0.0, 10.0, 20.0], "f2": [0.0, 10.0, 20.0]}, index=[7, 8, 9]
    )
    test = pd.DataFrame({"f1": [10.0], "f2": [10.0]}, index=[0])
    found = _pdf(PandasFaissExtension().calc(_ds(control), _ds(test)))
    assert found.iloc[0, 0] == 8


@pytest.mark.parametrize("mode", ["base", "auto", "fast"])
def test_faiss_modes_give_same_result_on_small_data(control, test_df, mode) -> None:
    base = _pdf(
        PandasFaissExtension(faiss_mode="base").calc(_ds(control), _ds(test_df))
    )
    other = _pdf(PandasFaissExtension(faiss_mode=mode).calc(_ds(control), _ds(test_df)))
    assert base.equals(other)


def test_prepare_indexes_selects_k_unique_distance_levels() -> None:
    index = np.array([[5, 6, 7, 8]])
    dist = np.array([[0.0, 0.0, 1.0, 2.0]])
    result = PandasFaissExtension._prepare_indexes(index, dist, 1)
    assert result.tolist() == [[5, 6]]  # both ties at the best distance are kept


def test_mahalanobis_transform_noop_without_matrix(control) -> None:
    ds = _ds(control)
    assert FaissExtension._mahalanobis_transform(ds, None) is ds


def test_mahalanobis_transform_applies_matrix(control) -> None:
    matrix = Dataset(
        roles={"a": FeatureRole(), "b": FeatureRole()},
        data=pd.DataFrame(
            [[2.0, 0.0], [0.0, 3.0]], index=["f1", "f2"], columns=["a", "b"]
        ),
        backend=BackendsEnum.pandas,
    )
    transformed = FaissExtension._mahalanobis_transform(_ds(control), matrix)
    np.testing.assert_allclose(
        _pdf(transformed).to_numpy(dtype=float),
        control.to_numpy() @ np.array([[2.0, 0.0], [0.0, 3.0]]),
        atol=1e-9,
    )


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------
def test_predict_before_fit_raises(control, test_df) -> None:
    with pytest.raises(ValueError, match="index is not created yet"):
        PandasFaissExtension().calc(_ds(control), _ds(test_df), mode="predict")


def test_predict_requires_test_data(control) -> None:
    with pytest.raises(ValueError, match="test_data is needed"):
        PandasFaissExtension().calc(_ds(control), None, mode="auto")


def test_fit_mode_returns_self_with_populated_index(control, test_df) -> None:
    extension = PandasFaissExtension()
    assert extension.index is None
    returned = extension.calc(_ds(control), _ds(test_df), mode="fit")
    assert returned is extension
    assert extension.index.ntotal == len(control)


def test_fit_then_predict_equals_auto(control, test_df) -> None:
    auto = _pdf(PandasFaissExtension().calc(_ds(control), _ds(test_df)))
    extension = PandasFaissExtension()
    extension.calc(_ds(control), _ds(test_df), mode="fit")
    split = _pdf(extension.calc(_ds(control), _ds(test_df), mode="predict"))
    pd.testing.assert_frame_equal(split, auto)


def test_predict_uses_test_data_for_equal_length_queries() -> None:
    control = pd.DataFrame(
        {"f1": [0.0, 1.0, 2.0, 3.0, 4.0], "f2": [0.0, 2.0, 4.0, 6.0, 8.0]}
    )
    test_df = control.copy()
    test_df["f1"] += 40.0
    test_df["f2"] += 80.0
    extension = PandasFaissExtension()
    extension.calc(_ds(control), _ds(test_df), mode="fit")

    found = _pdf(extension.calc(_ds(control), _ds(test_df), mode="predict"))

    expected = _brute_force(control, test_df, 1)[:, 0]
    assert found.iloc[:, 0].tolist() == expected.tolist()


def test_abstract_calc_raises() -> None:
    with pytest.raises(AbstractMethodError):
        FaissExtension.calc(PandasFaissExtension(), None)


# ---------------------------------------------------------------------------
# SparkFaissExtension
# ---------------------------------------------------------------------------
def test_spark_prefit_buffers_small_partitions_without_flattening() -> None:
    class FakeRDD:
        def __init__(self, partitions):
            self.partitions = partitions

        def mapPartitions(self, mapper):
            batches = []
            for partition in self.partitions:
                batches.extend(mapper(iter(partition)))
            return FakeRDD(batches)

        def toLocalIterator(self):
            return iter(self.partitions)

    class FakeVectorizedData:
        def __init__(self, partitions):
            self.rdd = FakeRDD(partitions)

        def select(self, _column):
            return self

    points = np.random.default_rng(0).normal(size=(40, 2)).astype(np.float32)
    partitions = [
        [{"_features": row.tolist()} for row in points[i : i + 2]]
        for i in range(0, len(points), 2)
    ]
    extension = SparkFaissExtension()
    extension._data_size = len(points)
    extension._compute_cluster_params()
    assert extension.k == 3

    extension._prefit(FakeVectorizedData(partitions), model_name="k-means")

    assert extension._centroids.shape == (3, 2)
    assert extension.index.nlist == 3


@pytest.mark.spark
def test_spark_extension_matches_brute_force(control, test_df, spark_session) -> None:
    ctrl = _ds(control.reset_index(drop=True), BackendsEnum.spark, spark_session)
    test = _ds(test_df.reset_index(drop=True), BackendsEnum.spark, spark_session)
    result = _pdf(SparkFaissExtension(n_neighbors=1).calc(ctrl, test))
    expected = _brute_force(
        control.reset_index(drop=True), test_df.reset_index(drop=True), 1
    )[:, 0]
    # Spark returns partitions in arbitrary row order; the index carries the query row id.
    assert result.sort_index().iloc[:, 0].tolist() == expected.tolist()


@pytest.mark.spark
@pytest.mark.xfail(
    strict=True,
    reason="Issue: Spark FAISS result drops the query-set index (0..n-1) while the Pandas "
    "result keeps the test index",
)
def test_spark_result_keeps_test_index(control, test_df, spark_session) -> None:
    ctrl = _ds(control, BackendsEnum.spark, spark_session)
    test = _ds(test_df, BackendsEnum.spark, spark_session)
    result = _pdf(SparkFaissExtension(n_neighbors=1).calc(ctrl, test))
    assert sorted(result.index) == sorted(test_df.index)


# ---------------------------------------------------------------------------
# FaissNearestNeighbors executor
# ---------------------------------------------------------------------------
def _experiment(n_each: int = 20, seed: int = 0) -> tuple[pd.DataFrame, ExperimentData]:
    rng = np.random.RandomState(seed)
    X = rng.normal(0, 1, (2 * n_each, 2))
    df = pd.DataFrame(
        {
            "f1": X[:, 0],
            "f2": X[:, 1],
            "t": np.r_[np.zeros(n_each, int), np.ones(n_each, int)],
        }
    )
    roles = {"f1": FeatureRole(), "f2": FeatureRole(), "t": TreatmentRole()}
    return df, ExperimentData(
        Dataset(roles=roles, data=df.copy(), backend=BackendsEnum.pandas)
    )


def test_executor_defaults() -> None:
    executor = FaissNearestNeighbors()
    assert (executor.n_neighbors, executor.two_sides, executor.test_pairs) == (
        1,
        False,
        False,
    )
    assert executor.faiss_mode == "auto"


def test_inner_function_matches_brute_force(control, test_df) -> None:
    result = FaissNearestNeighbors._inner_function(
        _ds(control), _ds(test_df), n_neighbors=1
    )
    assert (
        _pdf(result).iloc[:, 0].tolist()
        == _brute_force(control, test_df, 1)[:, 0].tolist()
    )


def test_execute_inner_function_returns_test_only_by_default(control, test_df) -> None:
    grouping = [("0", _ds(control)), ("1", _ds(test_df))]
    result = FaissNearestNeighbors._execute_inner_function(
        grouping, tmp_roles={}, n_neighbors=1, two_sides=False, test_pairs=False
    )
    assert set(result) == {"test"}


def test_execute_inner_function_two_sides(control, test_df) -> None:
    grouping = [("0", _ds(control)), ("1", _ds(test_df))]
    result = FaissNearestNeighbors._execute_inner_function(
        grouping, tmp_roles={}, n_neighbors=1, two_sides=True, test_pairs=False
    )
    assert set(result) == {"test", "control"}
    assert len(_pdf(result["control"])) == len(control)
    assert len(_pdf(result["test"])) == len(test_df)


def test_execute_inner_function_test_pairs_returns_control(control, test_df) -> None:
    grouping = [("0", _ds(control)), ("1", _ds(test_df))]
    result = FaissNearestNeighbors._execute_inner_function(
        grouping, tmp_roles={}, n_neighbors=1, two_sides=False, test_pairs=True
    )
    assert set(result) == {"control"}


def test_execute_default_one_sided_matching() -> None:
    _df, data = _experiment()
    out = FaissNearestNeighbors(grouping_role=TreatmentRole()).execute(data)
    matched = [
        c for c in out.ds.columns if isinstance(out.ds.roles[c], AdditionalMatchingRole)
    ]
    assert matched


def test_execute_two_sides_stores_matched_indexes() -> None:
    df, data = _experiment()
    executor = FaissNearestNeighbors(two_sides=True, grouping_role=TreatmentRole())
    out = executor.execute(data)
    matched = [
        c for c in out.ds.columns if isinstance(out.ds.roles[c], AdditionalMatchingRole)
    ]
    assert len(matched) == 1
    found = out.ds.backend_data.data[matched[0]]
    ctrl = df[df.t == 0][["f1", "f2"]]
    test = df[df.t == 1][["f1", "f2"]]
    np.testing.assert_array_equal(
        found.loc[test.index].to_numpy(), _brute_force(ctrl, test, 1)[:, 0]
    )
    np.testing.assert_array_equal(
        found.loc[ctrl.index].to_numpy(), _brute_force(test, ctrl, 1)[:, 0]
    )


def test_execute_two_sides_neighbours_come_from_opposite_group() -> None:
    df, data = _experiment()
    out = FaissNearestNeighbors(two_sides=True, grouping_role=TreatmentRole()).execute(
        data
    )
    col = next(
        c for c in out.ds.columns if isinstance(out.ds.roles[c], AdditionalMatchingRole)
    )
    found = out.ds.backend_data.data[col]
    for idx, match in found.items():
        assert df.t.loc[match] != df.t.loc[idx]


def test_pairs_not_found_error_is_exception() -> None:
    assert issubclass(PairsNotFoundError, Exception)


# ---------------------------------------------------------------------------
# NaN in the faiss result must still be reported as PairsNotFoundError
# ---------------------------------------------------------------------------
@pytest.mark.filterwarnings("ignore::FutureWarning", "ignore::UserWarning")
def test_execute_nan_matches_raise_pairs_not_found(monkeypatch) -> None:
    """Missing matches must be counted once, reported and rejected."""
    df, data = _experiment()
    executor = FaissNearestNeighbors(grouping_role=TreatmentRole())
    n_test = int((df.t == 1).sum())
    nan_matches = Dataset(
        roles={"indexes": AdditionalMatchingRole()},
        data=pd.DataFrame(
            {"indexes": [np.nan, *range(n_test - 1)]},
            index=df[df.t == 1].index,
        ),
        backend=BackendsEnum.pandas,
    )
    monkeypatch.setattr(executor, "calc", lambda **kwargs: {"test": nan_matches})
    count_nulls = Mock(wraps=nan_matches.count_nulls)
    monkeypatch.setattr(nan_matches, "count_nulls", count_nulls)
    with pytest.warns(UserWarning, match="nans"), pytest.raises(PairsNotFoundError):
        executor.execute(data)
    count_nulls.assert_called_once_with()


# ---------------------------------------------------------------------------
# FaissNearestNeighbors.execute with pre-built groups (bypasses count_groups)
# ---------------------------------------------------------------------------
def _with_groups(n_each: int = 20, seed: int = 0):
    df, data = _experiment(n_each, seed)
    ctrl, test = df[df.t == 0][["f1", "f2"]], df[df.t == 1][["f1", "f2"]]
    data.groups["t"] = {0: _ds(ctrl), 1: _ds(test)}
    return df, ctrl, test, data


def _matched(out) -> pd.DataFrame:
    cols = [
        c for c in out.ds.columns if isinstance(out.ds.roles[c], AdditionalMatchingRole)
    ]
    return out.ds.backend_data.data[cols]


def test_execute_with_groups_one_sided_fills_control_with_dummy() -> None:
    df, ctrl, test, data = _with_groups()
    out = FaissNearestNeighbors(grouping_role=TreatmentRole()).execute(data)
    found = _matched(out)
    assert found.shape == (len(df), 1)
    np.testing.assert_array_equal(
        found.loc[test.index].iloc[:, 0].to_numpy(), _brute_force(ctrl, test, 1)[:, 0]
    )
    assert (found.loc[ctrl.index].iloc[:, 0] == -1).all()


def test_execute_with_groups_two_sided() -> None:
    _df, ctrl, test, data = _with_groups()
    out = FaissNearestNeighbors(two_sides=True, grouping_role=TreatmentRole()).execute(
        data
    )
    found = _matched(out).iloc[:, 0]
    np.testing.assert_array_equal(
        found.loc[test.index].to_numpy(), _brute_force(ctrl, test, 1)[:, 0]
    )
    np.testing.assert_array_equal(
        found.loc[ctrl.index].to_numpy(), _brute_force(test, ctrl, 1)[:, 0]
    )


def test_execute_with_groups_test_pairs_matches_control_rows() -> None:
    _df, ctrl, test, data = _with_groups()
    out = FaissNearestNeighbors(test_pairs=True, grouping_role=TreatmentRole()).execute(
        data
    )
    found = _matched(out).iloc[:, 0]
    np.testing.assert_array_equal(
        found.loc[ctrl.index].to_numpy(), _brute_force(test, ctrl, 1)[:, 0]
    )
    assert (found.loc[test.index] == -1).all()


def test_execute_inner_function_test_pairs_two_sides() -> None:
    ctrl, test = _points(20, 0), _points(10, 1, start=100)
    grouping = [("0", _ds(ctrl)), ("1", _ds(test))]
    result = FaissNearestNeighbors._execute_inner_function(
        grouping, tmp_roles={}, n_neighbors=1, two_sides=True, test_pairs=True
    )
    assert set(result) == {"control", "test"}
    assert len(_pdf(result["control"])) == len(ctrl)


def test_execute_inner_function_test_pairs_two_sides_test_entry_has_test_rows() -> None:
    ctrl, test = _points(20, 0), _points(10, 1, start=100)
    grouping = [("0", _ds(ctrl)), ("1", _ds(test))]
    result = FaissNearestNeighbors._execute_inner_function(
        grouping, tmp_roles={}, n_neighbors=1, two_sides=True, test_pairs=True
    )
    assert len(_pdf(result["test"])) == len(test)
    assert len(_pdf(result["control"])) == len(ctrl)


def test_execute_with_groups_n_neighbors_two_gives_two_columns() -> None:
    df, _ctrl, _test, data = _with_groups()
    out = FaissNearestNeighbors(
        n_neighbors=2, two_sides=True, grouping_role=TreatmentRole()
    ).execute(data)
    found = _matched(out)
    assert found.shape == (len(df), 2)
    assert len(set(found.columns)) == 2


def test_set_global_match_indexes_maps_positions_to_labels() -> None:
    local = Dataset(
        roles={"m": AdditionalMatchingRole()},
        data=pd.DataFrame({"m": [0, 2]}),
        backend=BackendsEnum.pandas,
    )
    group = _ds(
        pd.DataFrame({"f1": [1.0, 2.0, 3.0], "f2": [0.0, 0.0, 0.0]}, index=[10, 20, 30])
    )
    result = FaissNearestNeighbors._set_global_match_indexes(local, ("0", group))
    assert list(_pdf(result)["m"]) == [10, 30]


def test_set_global_match_indexes_empty_returned_unchanged() -> None:
    empty = Dataset(
        roles={"m": AdditionalMatchingRole()},
        data=pd.DataFrame({"m": pd.Series(dtype=int)}),
        backend=BackendsEnum.pandas,
    )
    assert FaissNearestNeighbors._set_global_match_indexes(empty, ("0", empty)) is empty


def test_executor_fit_builds_index(control) -> None:
    fitted = FaissNearestNeighbors().fit(_ds(control))
    assert fitted.index.ntotal == len(control)


def test_executor_fit_returns_extension_that_predicts(control, test_df) -> None:
    result = FaissNearestNeighbors().fit(_ds(control)).predict(_ds(test_df))
    found = _pdf(result)
    expected = _brute_force(control, test_df, 1)[:, 0]
    assert found.iloc[:, 0].to_numpy().tolist() == expected.tolist()
    assert list(found.index) == list(test_df.index)
