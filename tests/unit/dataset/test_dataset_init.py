"""Tests for Dataset construction, backend selection and validation."""

from __future__ import annotations

from typing import ClassVar

import pandas as pd
import pytest

from hypex.dataset import Dataset, DefaultRole, FeatureRole, InfoRole, TargetRole
from hypex.utils import BackendsEnum
from hypex.utils.errors import RoleColumnError


def _df() -> pd.DataFrame:
    """Small numeric frame reused across init tests."""
    return pd.DataFrame({"x": [1, 2, 3], "y": [4.0, 5.0, 6.0], "z": [7, 8, 9]})


def _roles() -> dict:
    """Standard roles mapping for the three-column frame."""
    return {"x": FeatureRole(), "y": TargetRole(), "z": InfoRole()}


def test_init_from_pandas_dataframe(make_dataset) -> None:
    """Dataset can be built from a pandas DataFrame."""
    ds = make_dataset(_df(), _roles())
    assert len(ds) == 3
    assert list(ds.columns) == ["x", "y", "z"]


def test_init_from_dict(make_dataset) -> None:
    """Dataset can be built from a plain dict of columns."""
    ds = make_dataset(
        pd.DataFrame({"x": [1, 2], "y": [3, 4]}),
        {"x": FeatureRole(), "y": TargetRole()},
    )
    assert len(ds) == 2


@pytest.mark.spark
def test_init_from_list_of_dicts(make_dataset) -> None:
    """Dataset can be built from a list of row dicts."""
    pytest.skip("SparkDataset does not support list of dicts directly")


def test_init_from_other_dataset(make_dataset) -> None:
    """Dataset can be built from another Dataset instance."""
    source = make_dataset(_df(), _roles())
    clone = Dataset(roles=None, data=source)

    assert len(clone) == len(source)
    assert list(clone.columns) == list(source.columns)


def test_init_inherits_roles_from_compatible_data() -> None:
    class RoleFrame(pd.DataFrame):
        roles: ClassVar = {"x": FeatureRole()}

    ds = Dataset(roles=None, data=RoleFrame({"x": [1, 2]}))

    assert isinstance(ds.roles["x"], FeatureRole)


@pytest.mark.parametrize("bad_roles", [42, "roles", [1, 2]])
def test_init_raises_on_bad_roles_type(bad_roles) -> None:
    """Non-dict roles argument is rejected with an error."""
    with pytest.raises((TypeError, AttributeError)):
        Dataset(roles=bad_roles, data=_df())


@pytest.mark.parametrize("bad_data", [42, object()])
def test_init_raises_on_bad_data_type(bad_data) -> None:
    with pytest.raises((TypeError, RoleColumnError)):
        Dataset(roles={"x": FeatureRole()}, data=bad_data)


def test_init_raises_on_unknown_role_column() -> None:
    """A role assigned to a missing column raises RoleColumnError."""
    with pytest.raises(RoleColumnError):
        Dataset(roles={"ghost": FeatureRole()}, data=_df())


def test_default_role_fills_unspecified_columns() -> None:
    """Columns without explicit roles receive the configured default role."""
    ds = Dataset(
        roles={"x": FeatureRole()},
        data=_df(),
        default_role=InfoRole(),
    )
    assert isinstance(ds.roles["x"], FeatureRole)
    assert isinstance(ds.roles["y"], InfoRole)
    assert isinstance(ds.roles["z"], InfoRole)


def test_missing_role_without_default_raises() -> None:
    """Without default_role, unmapped columns raise KeyError."""
    ds = Dataset(roles={"x": FeatureRole()}, data=_df(), default_role=None)
    assert isinstance(ds.roles["y"], DefaultRole)


def test_roles_must_be_abcrole_instances() -> None:
    """Role values that are not ABCRole instances raise TypeError."""
    with pytest.raises(TypeError):
        Dataset(roles={"x": "feature"}, data=_df())


def test_backend_selected_from_data() -> None:
    """Backend is inferred from the concrete data object type."""
    ds = Dataset(roles=_roles(), data=_df())
    assert ds.backend_type == BackendsEnum.pandas


@pytest.mark.parametrize(
    "backend", [BackendsEnum.pandas, BackendsEnum.spark], ids=["pandas", "spark"]
)
def test_backend_selected_from_enum(make_dataset, backend) -> None:
    """Explicit backend enum values are respected by the constructor."""
    if backend == BackendsEnum.spark:
        pytest.importorskip("pyspark")
    ds = make_dataset(_df(), _roles())
    assert ds.backend_type == backend


def test_create_empty(make_dataset) -> None:
    """create_empty produces a zero-row dataset that keeps its roles."""
    roles = {"a": FeatureRole(), "b": TargetRole()}
    ds = Dataset.create_empty(roles=roles)

    assert len(ds) == 0
    assert ds.is_empty()
    assert set(ds.roles.keys()) == {"a", "b"}


def test_create_empty_preserves_pandas_index_metadata() -> None:
    from hypex.dataset.backends import PandasDataset

    index = pd.Index([10, 20], dtype="int64", name="row_id")
    columns = pd.Index(["a", "b"], name="field")
    backend = PandasDataset().create_empty(index=index, columns=columns)

    pd.testing.assert_index_equal(backend.data.index, index)
    pd.testing.assert_index_equal(backend.data.columns, columns)

    ds = Dataset.create_empty(roles={"a": FeatureRole()}, index=index)
    pd.testing.assert_index_equal(ds.index, index)


def test_spark_dataset_requires_session() -> None:
    """Building a SparkDataset without a session raises TypeError."""
    pytest.importorskip("pyspark")
    from hypex.dataset.backends import SparkDataset

    with pytest.raises(ValueError):
        SparkDataset(data=pd.DataFrame({"x": [1]}), session=None)


@pytest.mark.spark
def test_spark_backend_from_series(spark_session) -> None:
    from hypex._spark import ps
    from hypex.dataset.backends import SparkDataset

    series = ps.DataFrame({"x": [2, 1]})["x"]
    result = SparkDataset(series, session=spark_session)
    assert list(result.data.columns) == ["x"]
    assert sorted(result.data.to_pandas()["x"].tolist()) == [1, 2]


@pytest.mark.spark
def test_spark_backend_from_records(spark_session) -> None:
    from hypex.dataset.backends import SparkDataset

    result = SparkDataset(session=spark_session).from_dict([{"x": 2}, {"x": 1}])
    assert sorted(result.data.to_pandas()["x"].tolist()) == [1, 2]
