from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Literal

from ..dataset import ABCRole, Dataset, ExperimentData
from .abstract import MLtransformer


class MLScaler(MLtransformer):
    """Scale numeric features using statistical transformations.

    This transformer scales target columns using either standard scaling
    (z-score) or min-max normalization. The scaling parameters are learned
    and applied during fitting. Prediction uses the stored parameters to scale
    new data.

    Supported strategies:
        - 'standart': Standard scaling (z-score) with mean=0 and std=1
        - 'min-max': Min-max normalization to range [0, 1]

    Args:
        strategy: Scaling strategy to use. Defaults to 'standart'.
        target_roles: Role(s) identifying columns to scale. Defaults to None.
        key: Optional executor identifier.
        **kwargs: Additional keyword arguments for the calc method.

    Example:
        >>> from hypex.transformers import MLScaler
        >>> from hypex.dataset import FeatureRole
        >>> scaler = MLScaler(strategy='standart', target_roles=FeatureRole())
        >>> scaled_training = scaler.fit(training_data)
        >>> scaled_scoring = scaler.predict(scoring_data)
    """

    def __init__(
        self,
        strategy: Literal["standart", "min-max"] = "standart",
        target_roles: ABCRole | list[ABCRole] | None = None,
        key="",
        **kwargs
    ):
        super().__init__(target_roles, key, **kwargs)
        self.strategy = strategy
        self._model: defaultdict = defaultdict(dict)
        self._eps: float = 1e-8

    # ── fit ─────────────────────────────────

    def _minmax_fit(self, data: Dataset, columns: str | list[str]) -> None:
        """Learn min-max scaling parameters.

        Args:
            data: Input dataset.
            columns: Columns to scale.
        """
        stats = (
            data[columns]
            .agg(["min", "max"])
            .to_small_dataset()
            .to_dict()
            ["data"]
        )
        for key in stats["data"]:
            for idx, index in enumerate(stats["index"]):
                self._model[key][index] = stats["data"][key][idx]

    def _standart_fit(self, data: Dataset, columns: str | list[str]) -> None:
        """Learn standard scaling parameters.

        Args:
            data: Input dataset.
            columns: Columns to scale.
        """
        stats = (
            data[columns]
            .agg(["mean", "std"])
            .to_small_dataset()
            .to_dict()
            ["data"]
        )
        for key in stats["data"]:
            for idx, index in enumerate(stats["index"]):
                self._model[key][index] = stats["data"][key][idx]

    def fit(self, data: ExperimentData) -> ExperimentData:
        """Learn scaling parameters and scale the training columns in place.

        Select numeric columns by ``target_roles``. Learn their mean and
        standard deviation for ``'standart'`` scaling, or their minimum and
        maximum for ``'min-max'`` scaling. Apply the learned transformation to
        the input data and mark the scaler as fitted. Use ``predict`` to apply
        the same parameters to new data.

        Call ``fit(data)`` directly or use ``execute(data, mode=MLModeEnum.FIT)``
        to invoke it through the executor API. The default ``execute(data)``
        uses ``MLModeEnum.FIT_PREDICT`` and also scales the training data once.

        Args:
            data: Experiment data containing the training columns to scale.

        Returns:
            The same ``ExperimentData`` instance with the selected columns scaled.

        Raises:
            ValueError: If the configured scaling strategy is unsupported.

        Examples:
            Fit the scaler directly to standardize a feature column.

            >>> from hypex.dataset import DatasetAdapter, ExperimentData, FeatureRole
            >>> from hypex.transformers import MLScaler
            >>> from hypex.utils import MLModeEnum
            >>> dataset = DatasetAdapter.to_dataset(
            ...     {"x": [1.0, 2.0, 3.0]}, roles=FeatureRole(float), small=False
            ... )
            >>> training = ExperimentData(dataset)
            >>> scaler = MLScaler()
            >>> scaled = scaler.fit(training.copy())
            >>> round(float(scaled.ds["x"].mean()), 6)
            0.0
            >>> scaler.fitted
            True

            Use the executor API to fit and apply min-max scaling.

            >>> scaler = MLScaler(strategy="min-max")
            >>> scaled = scaler.execute(training.copy(), mode=MLModeEnum.FIT)
            >>> round(float(scaled.ds["x"].max()), 6)
            1.0
        """
        columns = data.field_search(
            roles=self.target_roles,
            search_types=[int, float],
        )
        if self.strategy == "standart":
            func = self._standart_fit
        elif self.strategy == "min-max":
            func = self._minmax_fit
        else:
            raise ValueError("Incorrect strategy. Use 'standart' or 'min-max'.")

        func(data.ds, columns)
        scaled_data = self.predict(data)
        self.is_fitted = True
        return scaled_data

    # ── predict ─────────────────────────────────

    def _minmax_predict(
        self, data: ExperimentData, columns: str | list[str]
    ) -> ExperimentData:
        """Apply min-max scaling to columns.

        Args:
            data: Input dataset.
            columns: Columns to scale.

        Returns:
            Experiment data with scaled columns.
        """
        for col in columns:
            if col not in self._model:
                raise KeyError(f"{col} wasn't in fit dataset.")
            data.ds[col] = (
                (data.ds[col] - self._model[col]["min"]) /
                (self._model[col]["max"] - self._model[col]["min"] + self._eps)
            )
        return data

    def _standart_predict(
        self, data: ExperimentData, columns: str | list[str]
    ) -> ExperimentData:
        """Apply standard scaling to columns.

        Args:
            data: Input dataset.
            columns: Columns to scale.

        Returns:
            Experiment data with scaled columns.
        """
        for col in columns:
            if col not in self._model:
                raise KeyError(f"{col} wasn't in fit dataset.")
            data.ds[col] = (
                (data.ds[col] - self._model[col]["mean"]) /
                (self._model[col]["std"] + self._eps)
            )
        return data

    def predict(self, data: ExperimentData) -> ExperimentData:
        """Apply learned scaling to target columns.

        This method can be used standalone or through ``execute``. When
        called standalone, it returns the data with scaled columns. When
        used through ``execute``, it applies the scaling to the dataset.

        Args:
            data: The experiment data container.

        Returns:
            The experiment data with scaled columns.

        Example:
            >>> scaler = MLScaler(strategy='standart')
            >>> scaler.fit(training_data)
            >>> scaled = scaler.predict(scoring_data)
        """
        columns = data.field_search(
            roles=self.target_roles,
            search_types=[int, float],
        )

        if self.strategy == "standart":
            func = self._standart_predict
        elif self.strategy == "min-max":
            func = self._minmax_predict
        else:
            raise ValueError("Incorrect strategy. Use 'standart' or 'min-max'.")

        return func(data, columns)

    # ── serialization ─────────────────────────────────

    def _save_model_backend(self, model: dict[str, Any], path: str, postfix: str):
        """Save scaling parameters to JSON file.

        Args:
            model: Dictionary of scaling parameters.
            path: Directory path to save the model.
            postfix: Postfix for the model filename.
        """
        if not model:
            raise ValueError(
                "MLScaler is not fitted. "
                "Run in FIT or FIT_PREDICT mode first, or load an artifact."
            )

        model_name = self.id + "_" + postfix
        model_path = os.path.join(path, f"{model_name}.json")
        with open(model_path, "w") as f:
            json.dump(model, f, indent=4)

    def _load_model_backend(self, path: str, postfix: str):
        """Load scaling parameters from JSON file.

        Args:
            path: Directory path containing the model file.
            postfix: Postfix for the model filename.

        Returns:
            Dictionary of loaded scaling parameters.
        """
        model_name = self.id + "_" + postfix
        model_path = os.path.join(path, f"{model_name}.json")
        if not os.path.isfile(model_path):
            raise FileExistsError(f"No file found for {model_name} executor.")
        with open(model_path) as f:
            model = json.load(f)
        return model
