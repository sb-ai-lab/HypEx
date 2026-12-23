from __future__ import annotations

from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from .._spark import is_spark_dataframe, ps, spark
from ..utils import (
    BackendsEnum,
    FromDictTypes,
    MultiFieldKeyTypes,
    ScalarType,
)
from ..utils.adapter import Adapter
from ..utils.errors import InvalidArgumentError
from .abstract import DatasetBase
from .backends import PandasDataset, SparkDataset
from .roles import (
    ABCRole,
    DefaultRole,
)


class Dataset(DatasetBase):
    def __init__(
        self,
        roles: dict[ABCRole, list[str] | str] | dict[str, ABCRole] | None,
        data: pd.DataFrame
        | spark.DataFrame
        | ps.DataFrame
        | PandasDataset
        | SparkDataset
        | DatasetBase
        | str
        | None = None,
        backend: BackendsEnum | None = None,
        default_role: ABCRole | None = None,
        session: spark.SparkSession | None = None,
        data_compression: Literal[
            "downcasting", "encoding", "auto", "disable"
        ] = "auto",
        persist_key: str | None = None,
    ):
        super().__init__(
            roles,
            data,
            backend,
            default_role,
            session,
            data_compression,
            persist_key=persist_key,
        )

    def to_small_dataset(self) -> SmallDataset:
        return SmallDataset(
            roles=self.roles,
            data=self.raw_data,
            default_role=self.default_role,
        )

    def sort(
        self,
        by: MultiFieldKeyTypes | None = None,
        ascending: bool = True,
        **kwargs,
    ):
        if by is None:
            return Dataset(
                roles=self.roles,
                data=self.backend_data.sort_index(ascending=ascending, **kwargs),
            )
        return Dataset(
            roles=self.roles,
            data=self.backend_data.sort_values(
                by=Adapter.to_list(by), ascending=ascending, **kwargs
            ),
        )


class SmallDataset(DatasetBase):
    def __init__(
        self,
        roles: dict[ABCRole, list[str] | str] | dict[str, ABCRole],
        data: (
            FromDictTypes
            | pd.DataFrame
            | ps.DataFrame
            | spark.DataFrame
            | pd.Series
            | PandasDataset
            | SparkDataset
            | str
            | None
        ) = None,
        default_role: ABCRole | None = None,
        session: spark.SparkSession | None = None,
        backend: BackendsEnum | None = None,
        persist_key: str | None = None,
    ):
        if isinstance(roles, dict) and data is not None:
            columns = None

            if hasattr(data, "columns"):
                cols = data.columns
                columns = cols.tolist() if hasattr(cols, "tolist") else list(cols)
            elif hasattr(data, "name") and data.name is not None:
                columns = [data.name]
            elif (
                isinstance(data, dict)
                and "data" in data
                and isinstance(data["data"], dict)
            ):
                columns = list(data["data"].keys())

            if columns:
                new_roles: dict[Any, Any] = {}
                for k, v in roles.items():
                    if isinstance(k, int):
                        if k in columns:
                            new_roles[k] = v
                        elif 0 <= k < len(columns):
                            new_roles[columns[k]] = v
                        else:
                            new_roles[str(k)] = v
                    else:
                        new_roles[k] = v
                roles = new_roles

        if isinstance(data, pd.Series):
            if data.name is None:
                data = data.to_frame(name="value")
            else:
                data = data.to_frame()

        backend_arg = (
            None
            if isinstance(data, (PandasDataset, SparkDataset))
            else BackendsEnum.pandas
        )
        super().__init__(
            roles,
            data,
            backend_arg,
            default_role,
            session,
            persist_key=persist_key,
        )

    @property
    def index(self):
        return self.backend_data.index

    @index.setter
    def index(self, value):
        self.backend_data.data.index = value

    @staticmethod
    def from_dict(
        data: FromDictTypes,
        roles: ABCRole | dict[str, ABCRole],
    ) -> SmallDataset:
        if not isinstance(roles, dict):
            if isinstance(roles, ABCRole):
                roles = {col: roles for col in cast("dict[Any, Any]", data).keys()}
            else:
                raise TypeError(f"Value {roles} is not a dict type.")

        payload: FromDictTypes
        if isinstance(data, dict) and "data" in data:
            payload = data
        elif isinstance(data, dict):
            payload = {"data": data}
        else:
            payload = data
        return SmallDataset(data=payload, roles=roles)

    def sort(
        self,
        by: MultiFieldKeyTypes | None = None,
        ascending: bool = True,
        **kwargs,
    ):
        if by is None:
            return Dataset(
                roles=self.roles,
                data=self._backend_data.sort_index(ascending=ascending, **kwargs),
            )
        return Dataset(
            roles=self.roles,
            data=self._backend_data.sort_values(
                by=Adapter.to_list(by), ascending=ascending, **kwargs
            ),
        )

    def reindex(self, labels, fill_value: Any | None = None):
        """Conform to new index labels; returns a full ``Dataset``."""
        return Dataset(
            self.roles, data=self._backend_data.reindex(labels, fill_value=fill_value)
        )

    def idxmax(self):
        return self._convert_data_after_agg(self._backend_data.idxmax())

    def transpose(
        self,
        roles: dict[str, ABCRole] | list[str] | None = None,
    ) -> Dataset:
        roles_names: list[str] | None = (
            list(roles.keys()) or [] if isinstance(roles, dict) else roles
        )
        result_data = self.backend_data.transpose(roles_names)
        if roles is None or isinstance(roles, list):
            names = result_data.columns if roles is None else roles
            roles = {column: DefaultRole() for column in names}

        return Dataset(roles=roles, data=result_data)

    def to_dataset(self) -> Dataset:
        return Dataset(
            roles=self.roles,
            data=self.raw_data,
            default_role=self.default_role,
        )


class DatasetAdapter(Adapter):
    @staticmethod
    def to_dataset(
        data: dict
        | Dataset
        | SmallDataset
        | np.ndarray
        | pd.DataFrame
        | spark.DataFrame
        | ps.DataFrame
        | list
        | str
        | int
        | float
        | bool,
        roles: ABCRole | dict[str, ABCRole],
        small: bool = True,
    ) -> Dataset | SmallDataset:
        """``small`` selects SmallDataset vs Dataset for dict/frame/dataset inputs;
        list, ndarray and scalar inputs always give a pandas-backed Dataset."""
        # Convert data based on its type
        if isinstance(data, dict):
            return DatasetAdapter.dict_to_dataset(data, roles, small)
        elif isinstance(data, pd.DataFrame) or is_spark_dataframe(data):
            if isinstance(roles, ABCRole):
                raise InvalidArgumentError("roles", "dict[str, ABCRole]")
            return DatasetAdapter.frame_to_dataset(data, roles, small)
        elif isinstance(data, list):
            if isinstance(roles, ABCRole):
                raise InvalidArgumentError("roles", "dict[str, ABCRole]")
            return DatasetAdapter.list_to_dataset(data, roles, small)
        elif isinstance(data, np.ndarray):
            return DatasetAdapter.ndarray_to_dataset(
                data, cast("dict[str, ABCRole]", roles), small
            )
        elif isinstance(data, (str, int, float, bool)):
            return DatasetAdapter.value_to_dataset(data, roles, small)
        elif isinstance(data, Dataset):
            if small:
                return data.to_small_dataset()
            return data
        elif isinstance(data, SmallDataset):
            if small:
                return data
            return data.to_dataset()
        else:
            raise InvalidArgumentError("data", "dict, pd.DataFrame, list, Dataset")

    @staticmethod
    def value_to_dataset(
        data: ScalarType,
        roles: ABCRole | dict[str, ABCRole],
        small: bool = True,
    ) -> Dataset | SmallDataset:
        """Wrap a scalar into a 1x1 pandas-backed ``Dataset``."""
        if isinstance(roles, ABCRole):
            roles = {"value": roles}
        return Dataset(
            roles=roles, data=pd.DataFrame({next(iter(roles.keys())): [data]})
        )

    @staticmethod
    def dict_to_dataset(
        data: dict,
        roles: ABCRole | dict[str, ABCRole],
        small: bool = True,
    ) -> Dataset | SmallDataset:
        roles_names = list(data.keys())
        result: Dataset | SmallDataset
        if isinstance(roles, dict):
            result = SmallDataset.from_dict(data=data, roles=roles)
        elif isinstance(roles, ABCRole):
            result = SmallDataset.from_dict(
                data=data, roles={name: roles for name in roles_names}
            )
        else:
            raise InvalidArgumentError("roles", "dict, ABCRole")
        if not small:
            result = result.to_dataset()
        return result

    @staticmethod
    def list_to_dataset(
        data: list,
        roles: dict[str, ABCRole],
        small: bool = True,
    ) -> Dataset | SmallDataset:
        """Wrap a list into a one-column pandas-backed ``Dataset``."""
        dataset_roles: dict[Any, ABCRole] = (
            roles if len(roles) > 0 else cast("dict[Any, ABCRole]", {0: DefaultRole()})
        )
        columns: list[Any] = [next(iter(roles.keys()))] if len(roles) > 0 else [0]
        result = Dataset(
            roles=dataset_roles,
            data=pd.DataFrame(data=data, columns=columns),
        )
        return result

    @staticmethod
    def frame_to_dataset(
        data: pd.DataFrame | spark.DataFrame | ps.DataFrame,
        roles: dict[str, ABCRole],
        small: bool = True,
    ) -> Dataset | SmallDataset:
        result: Dataset | SmallDataset
        if small:
            result = SmallDataset(
                roles=roles,
                data=data,
            )
        else:
            result = Dataset(
                roles=roles,
                data=data,
            )
        return result

    @staticmethod
    def ndarray_to_dataset(
        data: np.ndarray,
        roles: dict[str, ABCRole],
        small: bool = True,
    ) -> Dataset | SmallDataset:
        """Wrap a 2-D array into a pandas-backed ``Dataset``."""
        columns = range(data.shape[1]) if len(roles) == 0 else list(roles.keys())
        frame = pd.DataFrame(data=data, columns=columns)
        result = Dataset(
            roles=roles,
            data=frame,
        )
        return result
