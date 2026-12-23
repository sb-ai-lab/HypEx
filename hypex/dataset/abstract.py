from __future__ import annotations

import json
import sys
import warnings
from collections.abc import Iterable as IterableABC
from collections.abc import Sequence as SequenceABC
from copy import deepcopy
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Hashable,
    Iterable,
    Iterator,
    Literal,
    Protocol,
    TypeVar,
    cast,
)

import pandas as pd

if sys.version_info >= (3, 11):
    from typing import Self
else:
    from typing_extensions import Self
from numpy import ndarray

from .._spark import (
    SPARK_DATAFRAME_TYPES,
    SPARK_SERIES_TYPES,
    is_spark_dataframe,
    ps,
    require_pyspark,
    spark,
)
from ..config import DatasetConfig
from ..utils import (
    BackendsEnum,
    BackendTypeError,
    ConcatBackendError,
    ConcatDataError,
    DataTypeError,
    FromDictTypes,
    GenericManager,
    RoleColumnError,
    ScalarType,
)
from ..utils.adapter import Adapter
from .backends import PandasDataset, SparkDataset
from .roles import (
    ABCRole,
    DefaultRole,
    FilterRole,
    InfoRole,
    StatisticRole,
    default_roles,
)

_DatasetT_co = TypeVar("_DatasetT_co", bound="DatasetBase", covariant=True)


class GroupedDatasetProtocol(Protocol[_DatasetT_co]):
    def agg(self, func: str | dict[str, str] | list[str]) -> _DatasetT_co:
        pass

    def apply(self, func: Callable[..., Any]) -> _DatasetT_co:
        pass

    def count(self) -> _DatasetT_co:
        pass

    def sum(self, *cols: str) -> _DatasetT_co:
        pass

    def mean(self, *cols: str) -> _DatasetT_co:
        pass

    def min(self, *cols: str) -> _DatasetT_co:
        pass

    def max(self, *cols: str) -> _DatasetT_co:
        pass

    def first(self, *cols: str) -> _DatasetT_co:
        pass

    def last(self, *cols: str) -> _DatasetT_co:
        pass

    def std(self, *cols: str) -> _DatasetT_co:
        pass

    def var(self, *cols: str) -> _DatasetT_co:
        pass

    def median(self, *cols: str) -> _DatasetT_co:
        pass

    def prod(self, *cols: str) -> _DatasetT_co:
        pass

    def value_counts(self, *cols: str, _add_suffix: bool = False) -> _DatasetT_co:
        pass

    def size(self) -> _DatasetT_co:
        pass

    def __iter__(self) -> Iterator[Any]:
        pass

    def __len__(self) -> int:
        pass


class DatasetBase:
    DISPLAY_ROWS = 5
    DISPLAY_COLS = 10

    @dataclass
    class Locker:
        call_class: Any
        backend: Any
        roles: dict[str, Any]

        def __getitem__(self, item):
            t_data = self.backend.loc(item)
            return self.call_class(
                data=t_data,
                roles={k: v for k, v in self.roles.items() if k in t_data.columns},
            )

        def __setitem__(self, item, value):
            column_name = item[1]
            if column_name not in self.roles:
                raise KeyError(f"Role for column {column_name} not found")

            column_data_type = self.roles[column_name].data_type

            is_valid_type = (
                column_data_type is None
                or isinstance(value, column_data_type)
                or (
                    isinstance(value, IterableABC)
                    and all(isinstance(v, column_data_type) for v in value)
                )
            )

            if is_valid_type:
                if column_name not in self.backend.data.columns:
                    raise KeyError("Column must be added by using add_column method.")
                self.backend.data.loc[item] = value
            else:
                raise TypeError("Value type does not match the expected data type.")

    @dataclass
    class ILocker:
        call_class: Any
        backend: Any
        roles: dict[str, Any]

        def __getitem__(self, item):
            t_data = self.backend.iloc(item)
            return self.call_class(
                data=t_data,
                roles={k: v for k, v in self.roles.items() if k in t_data.columns},
            )

        def __setitem__(self, item, value):
            column_index = item[1]
            if column_index >= len(self.backend.data.columns):
                raise IndexError("Column index out of range")

            column_name = self.backend.data.columns[column_index]
            column_data_type = self.roles[column_name].data_type

            is_valid_type = (
                column_data_type is None
                or isinstance(value, column_data_type)
                or (
                    isinstance(value, IterableABC)
                    and all(isinstance(v, column_data_type) for v in value)
                )
            )

            if is_valid_type:
                self.backend.data.iloc[item] = value
            else:
                raise TypeError("Value type does not match the expected data type.")

    def to_backend(
        self,
        backend: BackendsEnum,
        session: spark.SparkSession | None = None,
    ) -> Self:
        """Convert dataset to the specified backend with index preservation.

        Delegates the actual conversion to the backend-specific
        ``to_backend()`` implementation. Semantic roles are deep-copied
        so the original dataset remains untouched.

        For ``BackendsEnum.spark`` targets the pandas index is explicitly
        saved as a temporary column before ``createDataFrame`` (which would
        otherwise drop it), then restored after conversion.

        Args:
            backend: Target backend enum value.
            session: Spark session. Required when converting to
                ``BackendsEnum.spark``. When ``None``, falls back to
                ``self.session``.

        Returns:
            A new ``Dataset`` instance with converted backend and preserved
            roles. Returns ``self`` when already on the target backend.

        Raises:
            ValueError: If *backend* is unsupported, *session* is missing
                for spark conversion, or the conversion would exceed
                memory limits (spark → pandas with large datasets).

        Example:
            >>> spark_ds = pandas_ds.to_backend(
            ...     backend=BackendsEnum.spark,
            ...     session=spark_session,
            ... )
            >>> pandas_ds = spark_ds.to_backend(backend=BackendsEnum.pandas)
        """
        # No-op when already on the target backend.
        if self.backend_type == backend:
            return self

        # Resolve session for spark targets.
        if backend == BackendsEnum.spark:
            require_pyspark()
            if session is None:
                session = self.session
            if session is None:
                raise ValueError(
                    "Spark session is required for spark backend conversion. "
                    "Pass the session argument or ensure the dataset has one."
                )

        new_backend_data = self._backend_data.to_backend(
            target_backend=backend,
            session=session,
        )

        return self._from_derived_backend(
            data=new_backend_data, roles=self.roles, session=session
        )

    @staticmethod
    def _select_backend_from_data(
        data: Any,
        session: spark.SparkSession | None = None,
        persist_key: str | None = None,
    ) -> PandasDataset | SparkDataset:
        if isinstance(data, (PandasDataset, SparkDataset)):
            return data
        elif isinstance(data, pd.DataFrame):
            return PandasDataset(data)
        elif is_spark_dataframe(data):
            return SparkDataset(data, session, persist_key=persist_key)
        raise TypeError(
            "data must be an instance of either"
            "pandas.DataFrame, spark.DataFrame or PandasDataset, SparkDataset"
        )

    def _select_non_encoding_columns(
        self,
        roles: dict[ABCRole, list[str] | str] | dict[str, ABCRole] | None = None,
    ) -> list[str] | None:
        columns = None
        if isinstance(roles, dict):
            column_roles = (
                self._parse_roles(roles)
                if any(isinstance(role, ABCRole) for role in roles)
                else cast("dict[str, ABCRole]", roles)
            )
            columns = []
            for column, role in column_roles.items():
                if role.data_type is str:
                    columns.append(column)
        return columns

    @staticmethod
    def _select_backend_from_str(
        data: Any,
        backend: BackendsEnum | None,
        data_compression: Literal["downcasting", "encoding", "auto", "disable"],
        session: spark.SparkSession | None = None,
        non_compresion_cols: list[str] | None = None,
        persist_key: str | None = None,
    ) -> PandasDataset | SparkDataset:
        if backend == BackendsEnum.pandas:
            return PandasDataset(data, data_compression, non_compresion_cols)
        elif backend == BackendsEnum.spark:
            return SparkDataset(data, session, persist_key=persist_key)
        elif backend is None:
            if session is not None:
                return SparkDataset(data, session, persist_key=persist_key)
            return PandasDataset(data, data_compression, non_compresion_cols)
        raise TypeError("Backend must be an instance of BackendsEnum")

    def _set_all_roles(self, roles: dict[str, ABCRole]) -> dict[str, ABCRole]:
        keys = list(roles.keys())
        for column in self.columns:
            if column not in keys:
                roles[column] = deepcopy(self.default_role) or DefaultRole()
        return roles

    def _set_empty_types(self, roles):
        columns_dtypes = self._backend_data.get_column_type(self._backend_data.columns)
        new_types = {}
        for column, role in roles.items():
            if role.data_type is None:
                role = deepcopy(role)
                roles[column] = role
                role.data_type = columns_dtypes[column]
            elif role.data_type != columns_dtypes[column]:
                new_types[column] = role.data_type

        self._backend_data = self._backend_data.update_column_type(new_types)

    def __init__(
        self,
        roles: dict[ABCRole, list[str] | str] | dict[str, ABCRole] | None = None,
        data: spark.DataFrame
        | ps.DataFrame
        | pd.DataFrame
        | PandasDataset
        | SparkDataset
        | FromDictTypes
        | str
        | DatasetBase
        | None = None,
        backend: BackendsEnum | None = None,
        default_role: ABCRole | None = None,
        session: spark.SparkSession | None = None,
        data_compression: Literal[
            "downcasting", "encoding", "auto", "disable"
        ] = "auto",
        persist_key: str | None = None,
    ):
        """Initialize the dataset.

        Args:
            persist_key (str | None): Lineage key of the persisted-plans bucket
                in the global :class:`~hypex.dataset.backends.persist_manager.PersistManager`.
                Generated when omitted. Inherited from the parent dataset when
                the new one is derived from it (``groupby(...).agg(...)``,
                backend transformations), so the persisted plans
                of the lineage stay reachable — references are never lost.
        """
        if backend is not None:
            non_compresion_cols = self._select_non_encoding_columns(roles)
            self._backend_data = self._select_backend_from_str(
                data,
                backend,
                data_compression,
                session,
                non_compresion_cols,
                persist_key=persist_key,
            )
        elif data is not None:
            if isinstance(data, DatasetBase):
                # Copies receive a separate cache ownership key.
                self._backend_data = deepcopy(data._backend_data)
            elif isinstance(data, (PandasDataset, SparkDataset)):
                self._backend_data = data
            elif isinstance(data, pd.DataFrame) or is_spark_dataframe(data):
                self._backend_data = self._select_backend_from_data(
                    data, session, persist_key=persist_key
                )
            else:
                if session is not None:
                    if isinstance(data, list):
                        raise TypeError(f"Unsupported data type: {type(data)}")
                    self._backend_data = SparkDataset(
                        data, session, persist_key=persist_key
                    )
                else:
                    self._backend_data = PandasDataset(data)
        else:
            if session is not None:
                self._backend_data = SparkDataset(
                    data, session, persist_key=persist_key
                )
            else:
                self._backend_data = PandasDataset(data)

        self.default_role = default_role
        parsed_roles: dict[str, ABCRole]
        if roles is None:
            inherited_roles = getattr(data, "roles", None)
            parsed_roles = inherited_roles if inherited_roles is not None else {}
        else:
            parsed_roles = (
                self._parse_roles(roles)
                if any(isinstance(role, ABCRole) for role in roles)
                else cast("dict[str, ABCRole]", roles)
            )

            if any(not isinstance(role, ABCRole) for role in parsed_roles.values()):
                raise TypeError("Roles must be instances of ABCRole type")

            if data is not None and hasattr(self._backend_data, "columns"):
                invalid_columns = [
                    i for i in parsed_roles if i not in self._backend_data.columns
                ]
                if invalid_columns:
                    raise RoleColumnError(invalid_columns, self._backend_data.columns)

        if data is not None and hasattr(self._backend_data, "columns"):
            parsed_roles = self._set_all_roles(parsed_roles)
            self._set_empty_types(parsed_roles)

        self._roles: dict[str, ABCRole] = parsed_roles
        self._tmp_roles: dict[str, ABCRole] = {}

        self.loc = self.Locker(
            call_class=self.__class__, backend=self._backend_data, roles=self.roles
        )
        self.iloc = self.ILocker(
            call_class=self.__class__, backend=self._backend_data, roles=self.roles
        )

    def _from_derived_backend(self, data, roles, session=None):
        # Derived backends already carry their lineage; keep the backend wrapper.
        result = self.__class__(roles=deepcopy(roles), data=data, session=session)
        result.tmp_roles = {
            c: deepcopy(role)
            for c, role in self.tmp_roles.items()
            if c in data.columns and role.data_type == result.roles[c].data_type
        }

        return result

    def persist(
        self,
        storage_level: Literal[
            "MEMORY_ONLY", "MEMORY_AND_DISK", "DISK_ONLY"
        ] = "MEMORY_AND_DISK",
        action: Literal["count", "head", "none"] = "count",
    ):
        """Persist the dataset in cache with automatic materialization.

        Reference tracking is done by the global ``StorageManager`` per
        dataset *lineage*:

        - ``action="none"`` / ``action="head"`` — accumulate the reference;
        - ``action="count"`` — release all previously
          accumulated references of the lineage, except the new one that
          triggered the action;
        - :meth:`unpersist` releases all accumulated references.
        """
        # Load after DatasetBase is defined to avoid a module-level import cycle.
        from .storage_manager import StorageManager

        StorageManager.instance().persist(self, storage_level, action)
        return self

    def unpersist(self, blocking: bool = False):
        """Release ALL references accumulated by the dataset lineage."""
        from .storage_manager import StorageManager

        persist_key = self.persist_key
        if persist_key is not None:
            StorageManager.instance().release_all(persist_key, blocking=blocking)
        return self

    @property
    def persist_key(self) -> str | None:
        return self._backend_data.persist_key

    def _acquire_cache(self, storage_level: str) -> Self | None:
        """Acquire a cache and return a stable snapshot for the ownership manager."""
        self._backend_data.persist(storage_level=storage_level)
        backend = self._backend_data.cache_snapshot()
        if backend is None:
            return None
        return self._from_derived_backend(data=backend, roles=self.roles)

    def same_cache(self, other: DatasetBase) -> bool:
        return self._backend_data.same_cache(other.backend_data)

    def materialize(self, action: Literal["count", "head", "none"]) -> None:
        self._backend_data.materialize(action)

    def release_cache(self, blocking: bool = False) -> None:
        """Release only this snapshot's cache, bypassing lineage ownership."""
        self._backend_data.unpersist(blocking=blocking)

    @property
    def is_persisted(self) -> bool:
        return self._backend_data.is_persisted

    def get_storage_level(self) -> str | None:
        return self._backend_data.get_storage_level()

    def get_cache_info(self) -> dict[str, Any]:
        return self._backend_data.get_cache_info()

    def checkpoint(self, eager: bool = True) -> Self:
        """Breaks the computation graph (Lineage) for the Spark backend.

        For the Pandas backend, this method acts as a no-op. It is critical
        for iterative processes (e.g., A/A and A/B tests) to prevent
        exponential slowdowns caused by the growth of the DAG in Spark.

        Args:
            eager: If ``True``, the checkpoint is executed eagerly,
                immediately materializing the DataFrame. If ``False``,
                the checkpoint is deferred until the next action.
                Defaults to ``True``.

        Returns:
            The dataset instance itself (``Self``) to allow method chaining.
        """
        self._backend_data.checkpoint(eager=eager)
        if eager:
            from .storage_manager import StorageManager

            persist_key = self.persist_key
            if persist_key is not None:
                StorageManager.instance().release_all(persist_key)
        return self

    def __repr__(self):
        n_cols = len(self.columns)
        n_rows = self._backend_data.shape[0]
        df = self._build_repr(n_cols, n_rows)
        return f"{df.to_string()}\n\n{n_rows} rows × {n_cols} columns"
        # return self.backend_data.__repr__

    def _repr_html_(self):
        n_cols = len(self.columns)
        n_rows = self._backend_data.shape[0]
        df = self._build_repr(n_cols, n_rows)
        html_table = df.to_html()
        html_info = f"""
        <div style="font-size: 12px; color: #bdbdbd; margin-top: 5px; font-family: monospace;">
            {n_rows} rows × {n_cols} columns
        </div>
        """
        return html_table + html_info

    def __len__(self) -> int:
        return self._backend_data.__len__()

    def __getitem__(
        self, item: str | int | Iterable[str | int] | slice | DatasetBase
    ) -> Self:
        if isinstance(item, DatasetBase):
            item = item.raw_data
        elif isinstance(item, slice):
            result = self._backend_data.__getitem__(item)
            return self._from_derived_backend(data=result, roles=self.roles)

        spark_types = SPARK_DATAFRAME_TYPES + SPARK_SERIES_TYPES
        if isinstance(item, (pd.DataFrame, pd.Series, *spark_types)):
            result_data = self._backend_data.__getitem__(item)
            res_cols = (
                list(result_data.columns)
                if hasattr(result_data, "columns")
                else self.columns
            )
            selected_roles = {col: self.roles.get(col, InfoRole()) for col in res_cols}
            result = self._from_derived_backend(data=result_data, roles=selected_roles)
            return result

        items = cast(
            "Iterable[str | int]",
            [item] if isinstance(item, str) or not isinstance(item, Iterable) else item,
        )
        dataset_roles = cast("dict[str | int, ABCRole]", self.roles)
        selected_roles = {
            column: (
                dataset_roles[column]
                if column in self.columns and dataset_roles.get(column, False)
                else InfoRole()
            )
            for column in items
        }
        result = self._from_derived_backend(
            data=self._backend_data.__getitem__(item), roles=selected_roles
        )
        return result

    def reset_index(self, drop: bool = False, **kwargs) -> Self:
        kwargs["inplace"] = False

        new_data = self._backend_data.reset_index(drop=drop, **kwargs)

        new_roles = deepcopy(self.roles)

        if not drop:
            for col in new_data.columns:
                if col not in new_roles:
                    new_roles[col] = deepcopy(self.default_role) or InfoRole()

        # return self.__class__(roles=new_roles, data=new_data)
        return self._from_derived_backend(data=new_data, roles=new_roles)

    def set_index(self, keys, drop=True, **kwargs) -> Self:
        new_data = self._backend_data.set_index(keys=keys, drop=drop, **kwargs)
        new_roles = deepcopy(self.roles)

        if drop:
            for col in Adapter.to_list(keys):
                del new_roles[col]

        return self._from_derived_backend(data=new_data, roles=new_roles)

    def __setitem__(self, key: str, value: Any) -> None:
        is_dataset_value = isinstance(value, DatasetBase)
        value_data_type = None
        if is_dataset_value:
            value_data_type = value.roles[value.columns[0]].data_type
        if key not in self.columns and isinstance(key, str):
            self.roles[key] = InfoRole()
            warnings.warn(
                "Column must be added by using add_column method.",
                category=SyntaxWarning,
            )
        else:
            column_data_type = self.roles[key].data_type
            if not (
                column_data_type is None
                or (is_dataset_value and value_data_type == column_data_type)
                or (
                    not is_dataset_value
                    and isinstance(value, Iterable)
                    and all(isinstance(v, column_data_type) for v in value)
                )
                or isinstance(value, column_data_type)
            ):
                raise TypeError("Value type does not match the expected data type.")
        self._backend_data.set_column(key, value)

    def _build_repr(self, n_cols, n_rows) -> pd.DataFrame:
        display_limit = (
            n_rows
            if n_rows <= DatasetConfig.DISPLAY_ROWS * 2
            else DatasetConfig.DISPLAY_ROWS
        )
        head = self._backend_data._display_head_tail(
            rows_display_limit=display_limit,
            cols_display_limit=DatasetConfig.DISPLAY_COLS,
            n_cols=n_cols,
            n_rows=n_rows,
        )

        if n_rows > DatasetConfig.DISPLAY_ROWS * 2:
            _tmp_tail = self._backend_data._display_head_tail(
                rows_display_limit=DatasetConfig.DISPLAY_ROWS,
                cols_display_limit=DatasetConfig.DISPLAY_COLS,
                n_cols=n_cols,
                n_rows=n_rows,
                tail=True,
            )

            tail = pd.concat(
                [
                    pd.DataFrame(
                        [["..."] * len(head.columns)],
                        index=["..."],
                        columns=head.columns,
                    ),
                    _tmp_tail,
                ],
                axis=0,
            )
            return pd.concat([head, tail], axis=0)
        else:
            return head

    @classmethod
    def create_empty(
        cls,
        roles: dict[str, ABCRole] | None = None,
        index=None,
        session=None,
        backend=BackendsEnum.pandas,
    ) -> Self:
        if roles is None:
            roles = {}
        index = [] if index is None else index
        columns = list(roles.keys())
        ds = cls(roles=roles, backend=backend, session=session)
        ds._backend_data = ds._backend_data.create_empty(index, columns)
        return ds

    @staticmethod
    def _parse_roles(roles: dict[Any, Any]) -> dict[str, ABCRole]:
        new_roles = {}
        roles = roles or {}
        for role in roles:
            r = default_roles.get(role, role)
            if isinstance(roles[role], list):
                for i in roles[role]:
                    new_roles[i] = deepcopy(r)
            else:
                new_roles[roles[role]] = deepcopy(r)
        return new_roles or roles

    def get(self, key: Any, default: Any = None) -> Any:
        result = self._backend_data.get(key, default)
        if result is default:
            return default

        return self._from_derived_backend(
            data=result,
            roles={
                k: deepcopy(v)
                for k, v in self.roles.items()
                if k in set(result.columns)
            },
        )

    def take(
        self,
        indices: int | list[int],
        axis: Literal["index", "columns", "rows"] | int = 0,
    ) -> Self:
        new_data = self._backend_data.take(indices=indices, axis=axis)
        new_roles = (
            {k: deepcopy(v) for k, v in self.roles.items() if k in new_data.columns}
            if axis == 1
            else deepcopy(self.roles)
        )
        return self._from_derived_backend(data=new_data, roles=new_roles)

    def __binary_magic_operator(self, other: Any, func_name: str) -> Any:
        if not isinstance(other, (self.__class__, str, int, float, bool, SequenceABC)):
            raise DataTypeError(type(other))

        self_raw = (
            self.backend_data.data
            if hasattr(self.backend_data, "data")
            else self.backend_data
        )
        other_raw: Any

        if isinstance(other, self.__class__):
            if type(other._backend_data) is not type(self._backend_data):
                raise BackendTypeError(
                    type(other._backend_data), type(self._backend_data)
                )
            other_raw = (
                other.backend_data.data
                if hasattr(other.backend_data, "data")
                else other.backend_data
            )

            if hasattr(other_raw, "columns") and hasattr(self_raw, "columns"):
                if len(other_raw.columns) == len(self_raw.columns) and list(
                    other_raw.columns
                ) != list(self_raw.columns):
                    rename_map = {
                        other_raw.columns[i]: self_raw.columns[i]
                        for i in range(len(self_raw.columns))
                    }
                    other_raw = other_raw.rename(columns=rename_map)
                if hasattr(self_raw, "columns") and not hasattr(other_raw, "columns"):
                    other_raw = other_raw.to_frame()
                    if other_raw.columns[0] != self_raw.columns[0]:
                        other_raw.columns = self_raw.columns
        else:
            other_raw = other

        # func = getattr(self_raw, func_name)
        func = getattr(self.backend_data, func_name)
        result_raw = func(other_raw)

        if hasattr(result_raw, "to_frame") and not hasattr(result_raw, "columns"):
            col_name = (
                result_raw.name
                if result_raw.name is not None
                else (self_raw.columns[0] if hasattr(self_raw, "columns") else "result")
            )
            result_raw = result_raw.to_frame(name=col_name)

        actual_columns = (
            list(result_raw.columns) if hasattr(result_raw, "columns") else []
        )
        new_roles = {}
        for col in actual_columns:
            new_roles[col] = deepcopy(
                self.roles.get(col, self.default_role or DefaultRole())
            )
            new_roles[col].data_type = None

        return self._from_derived_backend(
            data=result_raw, roles=new_roles, session=self.session
        )

    # Dataset comparisons are element-wise, not object identity predicates.
    def __eq__(self, other: Any) -> Self:  # type: ignore[override]
        return self.__binary_magic_operator(other=other, func_name="__eq__")

    def __ne__(self, other: Any) -> Self:  # type: ignore[override]
        return self.__binary_magic_operator(other=other, func_name="__ne__")

    def __le__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__le__")

    def __lt__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__lt__")

    def __ge__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__ge__")

    def __gt__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__gt__")

    # unary operators:
    def __pos__(self) -> Self:
        return self._from_derived_backend(
            roles=self.roles, data=(+self._backend_data), session=self.session
        )

    def __neg__(self) -> Self:
        return self._from_derived_backend(
            roles=self.roles, data=(-self._backend_data), session=self.session
        )

    def __abs__(self) -> Self:
        return self._from_derived_backend(
            roles=self.roles, data=abs(self._backend_data), session=self.session
        )

    def __invert__(self) -> Self:
        return self._from_derived_backend(
            roles=self.roles, data=(~self._backend_data), session=self.session
        )

    def __round__(self, ndigits: int = 0) -> Self:
        return self._from_derived_backend(
            roles=self.roles,
            data=round(self._backend_data, ndigits),
            session=self.session,
        )

    def __bool__(self) -> bool:
        return not self._backend_data.is_empty()

    # Binary math operators:
    def __add__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__add__")

    def __sub__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__sub__")

    def __mul__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__mul__")

    def __floordiv__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__floordiv__")

    def __div__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__div__")

    def __truediv__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__truediv__")

    def __mod__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__mod__")

    def __pow__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__pow__")

    def __and__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__and__")

    def __or__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__or__")

    # Right math operators:
    def __radd__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__radd__")

    def __rsub__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__rsub__")

    def __rmul__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__rmul__")

    def __rfloordiv__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__rfloordiv__")

    def __rdiv__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__rdiv__")

    def __rtruediv__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__rtruediv__")

    def __rmod__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__rmod__")

    def __rpow__(self, other: Any) -> Self:
        return self.__binary_magic_operator(other=other, func_name="__rpow__")

    def __deepcopy__(self, memo):
        """deepcopy dataset"""
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            if k.startswith("_abc_"):
                continue
            setattr(result, k, deepcopy(v, memo))

        return result

    def search_columns(
        self,
        roles: ABCRole | Iterable[ABCRole],
        tmp_role: bool = False,
        search_types: list[type] | None = None,
    ) -> list[str]:
        roles = roles if isinstance(roles, Iterable) else [roles]
        roles_for_search = self._tmp_roles if tmp_role else self.roles
        return [
            str(column)
            for column, role in roles_for_search.items()
            if any(
                isinstance(role, r.__class__)
                and (not search_types or role.data_type in search_types)
                for r in roles
            )
        ]

    def search_columns_by_type(self, search_types: list[type] | type) -> list[str]:
        search_types = (
            search_types if isinstance(search_types, Iterable) else [search_types]
        )
        return [
            str(column)
            for column, role in self.roles.items()
            if any(role.data_type == t for t in search_types)
        ]

    def replace_roles(
        self,
        new_roles_map: dict[ABCRole, list[str] | str] | dict[str, ABCRole] | ABCRole,
        tmp_role: bool = False,
        auto_roles_types: bool = False,
    ):
        roles_map = cast("dict[Any, Any]", new_roles_map)
        new_roles_map = self._parse_roles(
            {
                role: (
                    self.search_columns(column, tmp_role)
                    if isinstance(column, ABCRole)
                    else column
                )
                for column, role in roles_map.items()
            }
        )

        new_roles = {
            column: new_roles_map[column] if column in new_roles_map else role
            for column, role in self.roles.items()
        }

        if tmp_role:
            self._tmp_roles = new_roles
        else:
            self.roles = new_roles
            if auto_roles_types:
                self._set_empty_types(new_roles_map)

        return self

    @property
    def index(self) -> Any:
        return self._backend_data.index

    @index.setter
    def index(self, value):
        self._backend_data.index = value

    @property
    def data(self) -> pd.DataFrame | spark.DataFrame:
        return self._backend_data.to_public_data()

    @data.setter
    def data(self, value: pd.DataFrame | spark.DataFrame) -> None:
        self._backend_data.set_public_data(value)

    @property
    def raw_data(self) -> Any:
        """Raw backend frame (``pd.DataFrame`` or ``pyspark.pandas.DataFrame``)."""
        return self._backend_data.data

    @raw_data.setter
    def raw_data(self, value: Any) -> None:
        self._backend_data.data = value

    @property
    def columns(self) -> list[str]:
        return self._backend_data.columns

    @property
    def roles(self) -> dict[str, ABCRole]:
        return self._roles

    @roles.setter
    def roles(self, value: dict[str, ABCRole]) -> None:
        self._set_roles(new_roles_map=value, temp_role=False)

    @property
    def shape(self) -> tuple[int, int]:
        return self._backend_data.shape

    @property
    def tmp_roles(self) -> dict[str, ABCRole]:
        return self._tmp_roles

    @tmp_roles.setter
    def tmp_roles(self, value: dict[str, ABCRole]) -> None:
        self._set_roles(new_roles_map=value, temp_role=True)
        self._set_empty_types(self._tmp_roles)

    @property
    def session(self) -> spark.SparkSession | None:
        return self._backend_data.session

    @property
    def labels_dict(self):
        return self._backend_data.labels_dict

    @property
    def backend_type(self):
        if isinstance(self._backend_data, PandasDataset):
            return BackendsEnum.pandas
        elif isinstance(self._backend_data, SparkDataset):
            return BackendsEnum.spark
        else:
            raise ValueError("Unknown backend type")

    def _convert_data_after_agg(self, result: Any) -> Self | ScalarType | None:
        if result is None:
            return None

        # if isinstance(result, ScalarType):
        if GenericManager.check_type(result, ScalarType):
            return result

        if not hasattr(result, "columns"):
            return result

        roles: dict[str, ABCRole] = {
            column: StatisticRole() for column in result.columns
        }
        return self.__class__(data=result, roles=roles)

    def add_column(
        self,
        data: Any,
        role: dict[str, ABCRole] | None = None,
        index: Iterable[Hashable] | None = None,
    ):
        if role is None:
            if not isinstance(data, self.__class__):
                raise ValueError("If role is None, data must be a Dataset")
            if any([col in self.columns for col in data.columns]):
                raise ValueError("Columns with the same name already exist")
            self.roles.update(data.roles)
            self._backend_data.add_column(
                data.raw_data,
                data.columns,
                index,
            )
        else:
            if any([col in self.columns for col in role.keys()]):
                raise ValueError("Columns with the same name already exist")
            if isinstance(role, dict) and any(
                [not isinstance(r, ABCRole) for r in role.values()]
            ):
                raise TypeError("Role values must be of type ABCRole")
            if isinstance(data, self.__class__):
                data = data.raw_data
            self.roles.update(role)
            self._backend_data.add_column(data, list(role.keys()), index)
        return self

    def _check_other_dataset(self, other):
        if not isinstance(other, self.__class__):
            raise ConcatDataError(type(other))
        if type(other._backend_data) is not type(self._backend_data):
            raise ConcatBackendError(
                type(other._backend_data), type(self._backend_data)
            )

    def _to_numpy(self):
        """
        This method is extraordinary and regular user shouldn't use it.
        """
        return self._backend_data.to_numpy()

    def astype(
        self, dtype: dict[str, type], errors: Literal["raise", "ignore"] = "raise"
    ) -> Self:
        for col, _ in dtype.items():
            if (errors == "raise") and (col not in self.columns):
                raise KeyError(f"Column '{col}' does not exist in the Dataset.")

        new_data = self._backend_data.astype(dtype, errors)

        new_roles = deepcopy(self.roles)

        for col, target_type in dtype.items():
            if col in new_roles:
                new_roles[col].data_type = target_type

        return self._from_derived_backend(roles=new_roles, data=new_data)

    def append(
        self,
        other: DatasetBase | Iterable[DatasetBase],
        reset_index=False,
        axis: int = 0,
    ) -> Self:
        other = Adapter.to_list(other)

        new_roles = deepcopy(self.roles)
        for o in other:
            self._check_other_dataset(o)
            new_roles.update(o.roles)
        return self._from_derived_backend(
            roles=new_roles,
            data=self.backend_data.append(
                other=[o._backend_data for o in other],
                reset_index=reset_index,
                axis=axis,
            ),
        )

    def limit(self, num: int | None = None) -> Any:
        return self._from_derived_backend(
            data=self._backend_data.limit(num=num), roles=self.roles
        )

    def apply(
        self,
        func: Callable[..., Any],
        role: dict[str, ABCRole],
        axis: int = 0,
        **kwargs,
    ) -> Self:
        if self.is_empty():
            return deepcopy(self)
        tmp_data = self._backend_data.apply(
            func=func, axis=axis, column_name=next(iter(role.keys())), **kwargs
        )
        return self._from_derived_backend(
            data=tmp_data,
            roles=role,
        )

    def map(self, func: Callable[..., Any], na_action: Any = None, **kwargs) -> Self:
        return self._from_derived_backend(
            roles=self.roles,
            data=self._backend_data.map(func=func, na_action=na_action, **kwargs),
        )

    def map_index_values(
        self, labels: DatasetBase, columns: list[str] | None = None
    ) -> Self:
        """Map the row index and selected columns to values from a label dataset.

        ``labels`` must contain exactly one column. Its index provides source
        keys, and its values provide replacement labels. Missing mappings are
        represented as missing values.
        """
        if not isinstance(labels, self.__class__):
            raise DataTypeError(type(labels))
        if type(labels._backend_data) is not type(self._backend_data):
            raise BackendTypeError(type(labels._backend_data), type(self._backend_data))
        if len(labels.columns) != 1:
            raise ValueError("The labels dataset must contain exactly one column.")

        selected_columns = self.columns if columns is None else columns
        missing_columns = set(selected_columns) - set(self.columns)
        if missing_columns:
            raise KeyError(f"Columns not found: {sorted(missing_columns)}")

        new_roles = deepcopy(self.roles)
        label_role = next(iter(labels.roles.values()))
        for column in selected_columns:
            new_roles[column] = deepcopy(label_role)

        return self.__class__(
            roles=new_roles,
            data=self._backend_data.map_index_values(
                labels._backend_data, selected_columns
            ),
        )

    def is_empty(self) -> bool:
        return self._backend_data.is_empty()

    def unique(self) -> dict[str, list[Any]]:
        return self._backend_data.unique()

    def nunique(self, dropna: bool = False) -> dict[str, int]:
        return self._backend_data.nunique(dropna)

    def isin(self, values: Iterable[Any]) -> Self:
        role: ABCRole = FilterRole()
        return self._from_derived_backend(
            roles={column: role for column in self.roles.keys()},
            data=self._backend_data.isin(values),
        )

    def groupby(
        self, by: str | Iterable[str], **kwargs
    ) -> GroupedDatasetProtocol[Self]:
        by_list: list[str]
        if isinstance(by, str):
            by_list = [by]
        elif hasattr(by, "__iter__"):
            by_list = list(by)
        else:
            by_list = [cast(str, by)]

        by_arg = by_list[0] if len(by_list) == 1 else by_list

        from .groupby_dataset import GroupedDataset

        return GroupedDataset(
            backend_groupby=self._backend_data.groupby(by=by_arg, **kwargs),
            dataset_class=self.__class__,
            roles=self.roles,
            tmp_roles=self.tmp_roles,
            group_cols=by_list,
            backend_data=self._backend_data,
        )

    def fillna(
        self,
        values: ScalarType | dict[str, ScalarType] | None = None,
        method: Literal["bfill", "ffill"] | None = None,
        **kwargs,
    ) -> Self:
        if values is None and method is None:
            raise ValueError("Value or filling method must be provided")
        return self._from_derived_backend(
            roles=self.roles,
            data=self.backend_data.fillna(values=values, method=method, **kwargs),
        )

    def mean(self) -> Self | ScalarType | None:
        return self._convert_data_after_agg(self._backend_data.mean())

    def max(self) -> Self | ScalarType | None:
        return self._convert_data_after_agg(self._backend_data.max())

    def min(self) -> Self | ScalarType | None:
        return self._convert_data_after_agg(self._backend_data.min())

    def count(self) -> Self | ScalarType | None:
        if self.is_empty():
            return self.create_empty({role: InfoRole() for role in self.roles})
        return self._convert_data_after_agg(self._backend_data.count())

    def sum(self) -> Self | ScalarType | None:
        return self._convert_data_after_agg(self._backend_data.sum())

    def log(self) -> Self | ScalarType | None:
        return self._convert_data_after_agg(self._backend_data.log())

    def mode(self, numeric_only: bool = False, dropna: bool = True) -> Self:
        t_data = self._backend_data.mode(numeric_only=numeric_only, dropna=dropna)
        return self._from_derived_backend(
            data=t_data, roles={role: InfoRole() for role in t_data.columns}
        )

    def var(
        self, skipna: bool = True, ddof: int = 1, numeric_only: bool = False
    ) -> Self | ScalarType | None:
        return self._convert_data_after_agg(
            self._backend_data.var(skipna=skipna, ddof=ddof, numeric_only=numeric_only)
        )

    def agg(self, func: str | list) -> Self | ScalarType | None:
        return self._convert_data_after_agg(self._backend_data.agg(func))

    def std(self, skipna: bool = True, ddof: int = 1) -> Self | ScalarType | None:
        return self._convert_data_after_agg(
            self._backend_data.std(skipna=skipna, ddof=ddof)
        )

    def quantile(self, q: float = 0.5) -> Self | ScalarType | None:
        return self._convert_data_after_agg(self._backend_data.quantile(q=q))

    def coefficient_of_variation(self) -> Self | ScalarType | None:
        return self._convert_data_after_agg(
            self._backend_data.coefficient_of_variation()
        )

    def corr(self, method: str = "pearson", numeric_only: bool = False) -> Self:
        t_data = self._backend_data.corr(method=method, numeric_only=numeric_only)
        t_roles = {column: self.roles[column] for column in t_data.columns}
        return self._from_derived_backend(roles=t_roles, data=t_data)

    def value_counts(
        self,
        normalize: bool = False,
        sort: bool = True,
        ascending: bool = False,
        dropna: bool = True,
    ) -> Self:
        t_data = self._backend_data.value_counts(
            normalize=normalize, sort=sort, ascending=ascending, dropna=dropna
        )
        new_columns = (
            t_data.columns if hasattr(t_data, "columns") else list(t_data.data)
        )

        t_roles = {
            col_name: role
            for col_name, role in self.roles.items()
            if col_name in new_columns
        }

        column_name = "proportion" if normalize else "count"
        if column_name not in new_columns:
            t_data = t_data.rename(columns={0: column_name})

        t_roles[column_name] = StatisticRole()
        return self._from_derived_backend(roles=t_roles, data=t_data)

    def na_counts(self) -> Self | ScalarType | None:
        """Count NA values"""
        return self._convert_data_after_agg(self._backend_data.na_counts())

    def count_nulls(self) -> dict[str, int]:
        return self._backend_data.count_nulls()

    def isna(self) -> Self | ScalarType | None:
        return self._convert_data_after_agg(self._backend_data.isna())

    def reindex(self, labels, fill_value: Any | None = None) -> Self:
        """Conform to new index labels.

        Returns the same class as ``self``; ``SmallDataset`` overrides it to
        return ``Dataset``.
        """
        return self._from_derived_backend(
            roles=self.roles,
            data=self._backend_data.reindex(labels, fill_value=fill_value),
        )

    def dropna(
        self,
        how: Literal["any", "all"] = "any",
        subset: str | Iterable[str] | None = None,
        axis: Literal["index", "rows", "columns"] | int = 0,
    ) -> Self:
        new_data = self._backend_data.dropna(how=how, subset=subset, axis=axis)

        if hasattr(new_data, "data"):
            new_data = new_data.data

        new_roles = (
            self.roles
            if axis == 0
            else {column: self.roles[column] for column in new_data.columns}
        )
        return self._from_derived_backend(roles=new_roles, data=new_data)

    def drop(
        self,
        labels: str | None = None,
        axis: int | None = None,
        columns: str | Iterable[str] | None = None,
    ) -> Self:
        dropped_columns = []

        if columns is not None:
            dropped_columns = Adapter.to_list(columns)
        elif labels is not None and axis == 1:
            dropped_columns = Adapter.to_list(labels)

        new_data = self._backend_data.drop(labels=labels, axis=axis, columns=columns)

        new_roles = {
            column: deepcopy(role)
            for column, role in self.roles.items()
            if column not in dropped_columns and column in new_data.columns
        }

        new_tmp_roles = {
            column: deepcopy(role)
            for column, role in self._tmp_roles.items()
            if column not in dropped_columns and column in new_data.columns
        }

        result = self._from_derived_backend(roles=new_roles, data=new_data)
        result._tmp_roles = new_tmp_roles
        return result

    def filter(self, items=None, regex=None, axis=None):
        if isinstance(items, DatasetBase):
            return self[items]

        t_data = self._backend_data.filter(items=items, regex=regex, axis=axis)
        t_roles = {c: self.roles[c] for c in t_data.columns if c in self.roles.keys()}
        return self._from_derived_backend(roles=t_roles, data=t_data)

    def select(self, columns: str | list[str]):
        columns = Adapter.to_list(columns)
        return self.filter(items=columns, axis=1)

    def iselect(self, columns: int | list[int]):
        positions = Adapter.to_list(columns)
        selected_columns = [self.columns[n] for n in positions]
        return self.filter(items=selected_columns, axis=1)

    def select_dtypes(self, include: Any = None, exclude: Any = None):
        t_data = self._backend_data.select_dtypes(include=include, exclude=exclude)

        t_roles = {k: v for k, v in self.roles.items() if k in t_data.columns}
        return self._from_derived_backend(roles=t_roles, data=t_data)

    def merge(
        self,
        right,
        on: str | None = None,
        left_on: str | None = None,
        right_on: str | None = None,
        left_index: bool | None = None,
        right_index: bool | None = None,
        suffixes: tuple[str, str] = ("_x", "_y"),
        how: Literal["left", "right", "outer", "inner", "cross"] = "inner",
    ) -> Self:
        if not isinstance(right, self.__class__):
            raise DataTypeError(type(right))
        if type(right._backend_data) is not type(self._backend_data):
            raise BackendTypeError(type(right._backend_data), type(self._backend_data))

        t_data = self._backend_data.merge(
            right=right._backend_data,
            on=on,
            left_on=left_on,
            right_on=right_on,
            left_index=left_index,
            right_index=right_index,
            suffixes=suffixes,
            how=how,
        )

        t_roles = deepcopy(self.roles)
        t_roles.update(right.roles)

        for c in t_data.columns:
            if f"{c}".endswith(suffixes[0]) and c[: -len(suffixes[0])] in self.columns:
                t_roles[c] = self.roles[c[: -len(suffixes[0])]]
            if f"{c}".endswith(suffixes[1]) and c[: -len(suffixes[1])] in right.columns:
                t_roles[c] = right.roles[c[: -len(suffixes[1])]]

        new_roles = {c: t_roles[c] for c in t_data.columns}
        return self._from_derived_backend(roles=new_roles, data=t_data)

    def dot(self, other: DatasetBase | ndarray) -> DatasetBase:
        return self._from_derived_backend(
            roles=other.roles if isinstance(other, self.__class__) else {},
            data=self.backend_data.dot(
                cast(
                    Any,
                    other.backend_data if isinstance(other, self.__class__) else other,
                )
            ),
        )

    def sample(
        self,
        frac: float | None = None,
        n: int | None = None,
        random_state: int | None = None,
    ) -> Self:
        return self._from_derived_backend(
            roles=self.roles,
            data=self.backend_data.sample(frac=frac, n=n, random_state=random_state),
        )

    def random_split_labels(
        self,
        edges: list[int],
        labels: list[str],
        random_state: int | None = None,
        frac: float = 1.0,
        name: str = "split",
    ) -> Self:
        """
        Splits data into labeled groups using a scalable distributed algorithm.

        For Spark backend: Uses hash-based shuffling and distributed indexing (zipWithIndex)
        to avoid OOM errors associated with sorting and taking top-N rows.

        For Pandas backend: Uses standard sampling and positional labeling.

        Args:
            edges: Cumulative upper bounds for each label (e.g., [50M, 100M]).
            labels: List of label strings corresponding to edges.
            random_state: Seed for reproducibility.
            frac: Fraction of data to label (rest will be null if < 1.0).
            name: Name of the resulting column.

        Returns:
            A new Dataset instance containing the original index and the new 'name' column.
        """
        # Delegate to the backend implementation
        result_df = self._backend_data.random_split_labels(
            edges=edges,
            labels=labels,
            random_state=random_state,
            frac=frac,
            name=name,
        )

        # Wrap the result back into a Dataset
        # Note: The result only has the index and the 'name' column.
        # Roles should be minimal here, usually just InfoRole or StatisticRole for the split column.
        from .roles import InfoRole

        return self._from_derived_backend(
            roles={name: InfoRole()},
            data=result_df,
            session=self.session if hasattr(self, "session") else None,
        )

    def cov(self) -> DatasetBase:
        t_data = cast("PandasDataset | SparkDataset", self.backend_data.cov())
        return self._from_derived_backend(
            roles={column: DefaultRole() for column in t_data.columns}, data=t_data
        )

    def rename(self, names: dict[str, str]) -> Self:
        roles = {names.get(column, column): role for column, role in self.roles.items()}
        return self._from_derived_backend(
            roles=roles, data=self.backend_data.rename(names)
        )

    def replace(
        self, to_replace: Any = None, value: Any = None, regex: bool = False
    ) -> Self:
        return self._from_derived_backend(
            roles=self.roles,
            data=self._backend_data.replace(
                to_replace=to_replace, value=value, regex=regex
            ),
        )

    def list_to_columns(self, column: str) -> Self:
        if not pd.api.types.is_list_like(self.backend_data[column][0]):
            return self
        extended_data = self.backend_data.list_to_columns(column)
        extended_roles = {
            c: deepcopy(self.roles[column]) for c in extended_data.columns
        }
        extended_ds = self._from_derived_backend(
            roles=extended_roles, data=extended_data
        )
        return self.append(extended_ds, axis=1).drop(column, axis=1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self._backend_data.name,
            "roles": {
                "role_names": list(map(lambda x: x, list(self.roles.keys()))),
                "columns": list(self.roles.values()),
            },
            "data": self._backend_data.to_dict(),
        }

    def to_numpy(self) -> ndarray:
        return self._backend_data.to_numpy()

    def to_records(self) -> Any:
        return self._backend_data.to_records()

    def to_json(self, filename: str | None = None):
        if not filename:
            return json.dumps(self.to_dict())
        with open(filename, "w") as file:
            json.dump(self.to_dict(), file)

    @property
    def backend_data(self) -> PandasDataset | SparkDataset:
        return self._backend_data

    def get_values(
        self, row: str | int | None = None, column: str | None = None
    ) -> Any:
        return self._backend_data.get_values(row=row, column=column)

    def iget_values(self, row: int | None = None, column: int | None = None) -> Any:
        return self._backend_data.iget_values(row=row, column=column)

    def _set_roles(
        self,
        new_roles_map: (dict[ABCRole, list[str] | str] | dict[str, ABCRole] | ABCRole),
        temp_role: bool = False,
    ) -> Self | dict[str, ABCRole]:
        if not new_roles_map:
            if not temp_role:
                return self.roles
            else:
                self._tmp_roles = {}
                return self

        roles_map = cast("dict[Any, Any]", new_roles_map)
        keys, values = list(roles_map.keys()), list(roles_map.values())
        roles, columns_sets = (
            (keys, values) if isinstance(keys[0], ABCRole) else (values, keys)
        )

        new_roles = {}
        for role, columns in zip(roles, columns_sets):
            if isinstance(columns, list):
                for column in columns:
                    new_roles[column] = deepcopy(role)
            else:
                new_roles[columns] = deepcopy(role)

        if temp_role:
            self._tmp_roles = new_roles
        else:
            self._roles = new_roles

        return self

    def explode(self, column, ignore_index=False):
        result = self.backend_data.explode(column=column, ignore_index=ignore_index)
        new_roles = deepcopy(self.roles)
        new_roles[column] = type(new_roles[column])()

        return self._from_derived_backend(roles=new_roles, data=result)
