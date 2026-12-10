from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .._spark import (
    PYSPARK_AVAILABLE,
    Correlation,
    F,
    LinearRegression,
    SparkDF,
    StorageLevel,
    Summarizer,
    VectorAssembler,
    array_to_vector,
)
from ..config import MatchingConfig
from ..dataset import (
    ABCRole,
    AdditionalMatchingRole,
    Dataset,
    ExperimentData,
    FeatureRole,
    InfoRole,
    TargetRole,
)
from ..dataset.backends import PandasDataset, SparkDataset
from ..utils import Adapter
from ..utils.logger import logger
from ..utils.registry import backend_factory
from ._spark_checkpoint import checkpoint_spark_frame
from .abstract import Extension


def _variance_parameters(mean, std, matched_corr, outcome_corr, n, sign):
    """Solve the influence equation in standardized coordinates.

    The summary vector is [matched X, original X, original Y].  The two
    correlation matrices are for matched X and for (original X, Y).
    The original-outcome regression estimates group noise with residual df.
    """
    p = len(matched_corr)
    if n <= p + 1 or np.any(std[:p] == 0) or not np.isfinite(matched_corr).all():
        return None
    if np.linalg.matrix_rank(matched_corr) < p:
        return None
    # G = (n-1) diag(std) corr diag(std); d uses sums rather than means.
    imbalance = sign * (mean[:p] - mean[p : 2 * p])
    v = np.linalg.solve(matched_corr, imbalance / std[:p])
    v *= n / ((n - 1) * std[:p])

    # Constant features and constant outcomes contribute zero covariance.
    corr = np.nan_to_num(outcome_corr, nan=0.0)
    active = std[p:-1] > 0
    design = corr[:-1, :-1][np.ix_(active, active)]
    cross = corr[:-1, -1][active]
    coefs, _, rank, _ = np.linalg.lstsq(design, cross, rcond=None)
    raw_slopes = np.zeros(p)
    raw_slopes[active] = coefs * std[-1] / std[p:-1][active]
    # var_samp of these scaled residuals equals RSS / (n - rank - 1).
    df_scale = np.sqrt((n - 1) / (n - rank - 1))
    return mean, v, raw_slopes, df_scale


def _pandas_parameters(frame, columns, sign):
    values = frame[columns].to_numpy(dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        return None
    p = (len(columns) - 1) // 2
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1)
    z = (values - mean) / np.where(std > 0, std, 1)
    matched, original = z[:, :p], z[:, p:]
    return _variance_parameters(
        mean,
        std,
        matched.T @ matched / (len(z) - 1),
        original.T @ original / (len(z) - 1),
        len(z),
        sign,
    )


def _spark_parameters(frame, columns, sign):
    # MLlib computes the two small correlation matrices on executors. The
    # driver only receives O(p²) statistics, never the training observations.
    assembled = VectorAssembler(
        inputCols=columns, outputCol="_ate_x", handleInvalid="keep"
    ).transform(frame)
    vector = F.col("_ate_x")
    summary = assembled.select(
        Summarizer.metrics("count", "mean", "std").summary(vector)
    ).first()[0]
    n = summary["count"]
    mean, std = summary["mean"].toArray(), summary["std"].toArray()
    p = (len(columns) - 1) // 2
    if (
        n <= p + 1
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or (std[:p] == 0).any()
    ):
        return None
    scale = np.where(std > 0, std, 1)
    standardized = [
        (F.col(c) - float(m)) / float(s) for c, m, s in zip(columns, mean, scale)
    ]

    def correlation(start, stop):
        block = frame.select(
            array_to_vector(F.array(*standardized[start:stop])).alias("_block")
        )
        return Correlation.corr(block, "_block").first()[0].toArray()

    return _variance_parameters(
        mean, std, correlation(0, p), correlation(p, len(columns)), n, sign
    )


def _warn_unavailable():
    warnings.warn(
        "Conditional ATE variance requires finite two-sided OLS data, "
        "a full-rank matched design and residual degrees of freedom; "
        "using the original matching variance.",
        RuntimeWarning,
        stacklevel=3,
    )


class BiasExtension(Extension):
    """Base class for estimating selection bias after matching using linear regression.

    This extension quantifies the residual bias between treatment and control groups
    that remains after the matching procedure. It uses a linear regression model
    trained on the matched sample to predict the counterfactual outcome, then
    computes the difference between the observed and predicted values.

    The bias is defined as:
        - For both groups: bias = (X_matched - X) @ donor_outcome_slopes.

    Subclasses must implement backend-specific logic for Pandas and Spark.

    Attributes:
        grouping_role: Role defining the treatment assignment column.
        target_roles: Role(s) defining the target outcome column(s).
        target_field: Resolved name of the target column.
        group_field: Resolved name of the grouping column.
        features: List of feature column names used for regression.
    """

    def __init__(
        self,
        grouping_role: ABCRole,
        target_roles: list[ABCRole],
    ):
        """Initialize the BiasExtension.

        Args:
            grouping_role: The role identifying the treatment/control grouping column.
            target_roles: The role(s) identifying the target outcome column(s).
        """
        super().__init__()
        self.grouping_role = grouping_role
        self.target_roles = target_roles

        self.target_field = None
        self.group_field = None
        self.features = None

    def _set_columns(self, data: Dataset) -> list[str]:
        """Resolve and store target and group field names from the dataset.

        Args:
            data: The input dataset to search for roles.

        Returns:
            List of resolved column names (target and group).
        """
        self.target_field = data.search_columns(self.target_roles)[0]
        self.group_field = data.search_columns(self.grouping_role)[0]

    @staticmethod
    def prepare_data(data: ExperimentData) -> Dataset:
        """Prepare matched data from experiment data (backend-specific)."""
        raise NotImplementedError

    @staticmethod
    def calc_bias(X: Dataset, X_matched: Dataset, coefficients: np.ndarray[float]):
        """Calculate bias using feature differences and regression coefficients."""
        raise NotImplementedError

    def calc(self, data: Dataset, **kwargs):
        """Return the bias columns without computing their ATE variance."""
        result, _ = self._fit(data, ate_inference=False)
        return result

    def calc_with_ate_variance(self, data: Dataset):
        """Return the usual bias columns and their conditional ATE variance."""
        return self._fit(data, ate_inference=True)

    def _fit(self, data: Dataset, ate_inference: bool):
        raise NotImplementedError

    def _calc_coefs(self, data: Dataset) -> np.ndarray:
        """Compute linear regression coefficients for each group."""
        raise NotImplementedError

    @staticmethod
    def _extract_info(data: Dataset) -> tuple[Dataset, list[str], list[str]]:
        """Extract neighbor indices and numeric columns from the dataset.

        Args:
            data: The dataset containing matching results and features.

        Returns:
            A tuple containing:
                - List of column names containing neighbor indices.
                - List of numeric column names (features and targets).

        Raises:
            ValueError: If no matching index columns are found.
        """
        neighbors_cols = data.search_columns(AdditionalMatchingRole())
        if len(neighbors_cols) == 0:
            raise ValueError("No indexes were found")

        numeric_cols = data.search_columns(
            roles=[
                FeatureRole(),
                TargetRole(),
            ],
            search_types=[int, float],
        )
        return neighbors_cols, numeric_cols


@backend_factory.register(BiasExtension, PandasDataset)
class PandasBisaExtesion(BiasExtension):
    """Pandas backend implementation for bias estimation.

    Performs in-memory ordinary least squares (OLS) regression using
    `numpy.linalg.lstsq` to estimate coefficients, and vectorized
    NumPy operations to compute the final bias adjustments.
    """

    @staticmethod
    def _prepare_data(
        data: Dataset, neighbors_cols: list[str] | str, numeric_cols: list[str] | str
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Prepare matched features for bias estimation using Pandas.

        Unstacks the neighbor indices from wide to long format, fetches the
        corresponding features for each matched neighbor, and aggregates them
        by computing the mean across all neighbors for each initial observation.

        Args:
            data: The input dataset containing features and neighbor indices.
            neighbors_cols: Column name(s) containing the indices of matched neighbors.
            numeric_cols: Numeric column names (features and target) to aggregate.

        Returns:
            A tuple containing:
            - The original neighbor indices DataFrame.
            - A DataFrame with aggregated matched features, suffixed with '_matched'.
        """
        neighbors_cols = Adapter.to_list(neighbors_cols)
        numeric_cols = Adapter.to_list(numeric_cols)
        t_data = data[numeric_cols].raw_data
        indexes = data[neighbors_cols].raw_data

        # Melt the neighbor indexes to long format
        melted = indexes.stack().reset_index()
        melted.columns = ["initial_index", "neighbor_col", "match_index"]
        melted = melted.dropna(subset=["match_index"])

        # filter out dummy match markers (-1) that indicate
        #    "no valid match found". These are NOT valid row labels.
        melted = melted[melted["match_index"] != -1]

        if melted.empty:
            # No valid matches at all — return empty matched_data
            empty_matched = pd.DataFrame(
                columns=[f"{col}_matched" for col in numeric_cols]
            )
            return indexes, empty_matched

        # Fetch the features of the matched units
        matched_features = t_data.loc[melted["match_index"]].copy()
        matched_features.index = melted["initial_index"].values

        # Group by original index and calculate mean
        matched_data = matched_features.groupby(level=0).mean()
        matched_data = matched_data.rename(
            columns={col: f"{col}_matched" for col in numeric_cols}
        )

        return indexes, matched_data

    def _calc_coefs(self, data: pd.DataFrame) -> np.ndarray:
        """Calculate linear regression coefficients for each group using OLS.

        Handles missing matched values (NaN) by filtering them out before
        regression.  Returns zero coefficients when regression is not
        feasible (too few observations or singular matrix).

        Args:
            data: DataFrame containing original and matched features/targets,
                along with the grouping column.

        Returns:
            A numpy array of shape ``(2, n_features)`` containing the
            regression coefficients for group 1 (control) and group 2
            (treatment).
        """
        group_1, group_2, *_ = sorted(data[self.group_field].unique())

        features = [col + "_matched" for col in self.features]
        target = self.target_field + "_matched"
        n_coefs = len(features)

        def _get_weights(group_data: pd.DataFrame) -> np.ndarray:
            """Fit OLS on a single group, tolerating NaN / inf rows."""
            # ── FIX: drop rows where ANY matched feature or target is NaN
            valid_mask = group_data[[*features, target]].notna().all(axis=1)
            group_data = group_data.loc[valid_mask]

            # Need at least (n_features + 1) rows for a full-rank system
            # (+1 for the intercept column).
            if len(group_data) < n_coefs + 1:
                return np.zeros(n_coefs)

            X = group_data[features].values.astype(np.float64)
            y = group_data[target].values.astype(np.float64)

            # ── FIX: guard against residual inf / NaN values
            finite_mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
            X = X[finite_mask]
            y = y[finite_mask]

            if len(X) < n_coefs + 1:
                return np.zeros(n_coefs)

            X_with_intercept = np.c_[np.ones(X.shape[0]), X]
            try:
                weights, _, _, _ = np.linalg.lstsq(X_with_intercept, y, rcond=None)
            except np.linalg.LinAlgError:
                # Singular or non-convergent system → zero coefficients
                return np.zeros(n_coefs)

            # Drop the intercept weight; keep feature coefficients only.
            return weights[1:]

        fit_data_1 = data[data[self.group_field] == group_1]
        weights_1 = _get_weights(fit_data_1)

        fit_data_2 = data[data[self.group_field] == group_2]
        weights_2 = _get_weights(fit_data_2)

        return np.array([weights_1, weights_2])

    def _calc_bias(
        self,
        data: pd.DataFrame,
        coefficients_1: np.ndarray,
        coefficients_2: np.ndarray,
    ) -> pd.DataFrame:
        """Compute the final bias adjustment for each observation.

        Calculates the dot product between the feature differences
        ``(X_matched − X)`` and the group-specific regression
        coefficients.  Observations with missing matched features
        receive zero bias correction.

        Args:
            data: DataFrame containing original and matched features.
            coefficients_1: Regression coefficients for the control group.
            coefficients_2: Regression coefficients for the treatment group.

        Returns:
            A DataFrame indexed by the original observation index,
            containing the calculated ``bias`` and ``matched_target``.
        """
        group_1, group_2, *_ = sorted(data[self.group_field].unique())

        bias = np.zeros(len(data))
        mask_1 = data[self.group_field] == group_1
        mask_2 = data[self.group_field] == group_2

        features = self.features
        matched_features = [col + "_matched" for col in features]

        def _dot_safe(mask: pd.Series, coefs: np.ndarray) -> None:
            """Compute bias for the masked rows, replacing NaN with 0."""
            if not mask.any():
                return
            diff = (
                data.loc[mask, matched_features].values
                - data.loc[mask, features].values
            )
            # NaN in diff → no matched data → zero correction
            diff = np.nan_to_num(diff, nan=0.0, posinf=0.0, neginf=0.0)
            bias[mask.values] = diff @ coefs

        _dot_safe(mask_1, coefficients_1)
        _dot_safe(mask_2, coefficients_2)

        # ── matched_target: keep NaN for unmatched observations.
        #    Downstream MatchingMetrics will exclude them from
        #    the treatment effect estimation.
        matched_target_col = self.target_field + "_matched"
        matched_target = data[matched_target_col].values.copy()
        nan_mask = ~np.isfinite(matched_target)

        n_unmatched = int(nan_mask.sum())
        if n_unmatched > 0:
            warnings.warn(
                f"BiasExtension: {n_unmatched} of {len(data)} observations "
                f"have no valid match. They will be excluded from the "
                f"treatment effect estimation. "
                f"Match rate: {1 - n_unmatched / len(data):.1%}.",
                UserWarning,
                stacklevel=2,
            )

        final_data = pd.DataFrame(
            {
                "index": data.index,
                "bias": bias,
                "matched_target": matched_target,
            }
        )
        final_data = final_data.set_index("index")
        return final_data

    def _fit(self, data: Dataset, ate_inference: bool):
        """Execute the full bias estimation pipeline for Pandas datasets.

        Args:
            data: The input dataset with matched indices and features.
            ate_inference: Also compute the conditional ATE variance.

        Returns:
            A Dataset containing the ``bias`` and ``matched_target``
            columns, indexed by the original observation IDs.
        """
        self._set_columns(data)
        neighbors_cols, numeric_cols = self._extract_info(data)
        self.features = [
            col
            for col in numeric_cols
            if col != self.group_field and col != self.target_field
        ]

        _, matched_data = self._prepare_data(
            data=data,
            neighbors_cols=neighbors_cols,
            numeric_cols=numeric_cols,
        )

        initial_data = data[[*numeric_cols, self.group_field]].raw_data
        initial_data = initial_data.join(matched_data, how="left")

        # ── Early exit: no valid matches at all ──────────────────────
        matched_cols = [f"{c}_matched" for c in numeric_cols]
        has_matched_cols = all(c in initial_data.columns for c in matched_cols)
        if (
            not has_matched_cols
            or matched_data.empty
            or initial_data[matched_cols].isna().all().all()
        ):
            warnings.warn(
                "BiasExtension: no valid matches found for any observation. "
                "Treatment effect estimation will produce NaN results.",
                UserWarning,
                stacklevel=2,
            )
            final_data = pd.DataFrame(
                {
                    "bias": np.nan,
                    "matched_target": np.nan,
                },
                index=initial_data.index,
            )
            return Dataset(
                roles={"bias": InfoRole(), "matched_target": InfoRole()},
                data=final_data,
            ), None

        # ── Normal path: regression + bias ───────────────────────────
        coefficients_1, coefficients_2 = self._calc_coefs(initial_data)
        final_data = self._calc_bias(initial_data, coefficients_1, coefficients_2)
        variance = None
        if ate_inference and self.features:
            variance = self._ate_variance(initial_data, data[neighbors_cols].raw_data)
        return Dataset(
            roles={"bias": InfoRole(), "matched_target": InfoRole()},
            data=final_data,
        ), variance

    def _ate_variance(self, data, neighbors):
        columns = [f"{c}_matched" for c in self.features] + [
            *self.features,
            self.target_field,
        ]
        valid = neighbors.notna() & neighbors.ne(-1)
        count = valid.sum(axis=1)
        if (count == 0).any():
            if (count > 0).groupby(data[self.group_field]).any().all():
                _warn_unavailable()
            return None
        pair_weight = pd.Series(index=data.index, dtype=float)
        own_weight = pd.Series(index=data.index, dtype=float)
        noise = {}
        for sign, (group_id, group) in zip(
            (-1, 1), data.groupby(self.group_field, sort=True)
        ):
            params = _pandas_parameters(group, columns, sign)
            if params is None:
                _warn_unavailable()
                return None
            mean, direction, slopes, df_scale = params
            p = len(self.features)
            h = (group[columns[:p]].to_numpy() - mean[:p]) @ direction
            residual = (
                group[self.target_field]
                - mean[-1]
                - (group[self.features] - mean[p:-1]) @ slopes
            )
            noise[group_id] = residual.var() * df_scale**2
            own_weight.loc[group.index] = sign
            pair_weight.loc[group.index] = (h - sign) / count.loc[group.index]
        # Use the observed number of donors for each matched mean (including ragged K).
        donors = neighbors.where(valid).stack()
        contribution = (
            pd.Series(
                pair_weight.reindex(donors.index.get_level_values(0)).to_numpy(),
                index=donors.to_numpy(),
            )
            .groupby(level=0)
            .sum()
        )
        weight = own_weight + contribution.reindex(data.index, fill_value=0)
        return float(
            (weight**2 * data[self.group_field].map(noise)).sum() / len(data) ** 2
        )


@logger.log_methods(log_args=False, log_result=False, private=True, static=True)
@backend_factory.register(BiasExtension, SparkDataset)
class SparkBisaExtesion(BiasExtension):
    """Spark backend implementation for distributed bias estimation.

    Leverages PySpark's distributed DataFrame operations and MLlib's
    LinearRegression to fit models and compute bias adjustments across
    large-scale datasets partitioned by the grouping column.

    Attributes:
        STORAGE_DICT: dict with storages that are used in HypEx
        for caching Datasets.
    """

    STORAGE_DICT = (
        {
            "MEMORY_ONLY": StorageLevel.MEMORY_ONLY,
            "MEMORY_AND_DISK": StorageLevel.MEMORY_AND_DISK,
            "DISK_ONLY": StorageLevel.DISK_ONLY,
        }
        if PYSPARK_AVAILABLE
        else {}
    )

    @staticmethod
    def _prepare_data(
        data: Dataset,
        neighbors_cols: list[str] | str,
        numeric_cols: list[str] | str,
        count_matches: bool = False,
    ) -> SparkDF:
        """Prepare matched features for bias estimation using PySpark.

        Explodes the neighbor indices, joins with the original feature data,
        and aggregates by computing the mean of matched features for each
        initial observation.

        Args:
            data: The input dataset.
            neighbors_cols: Column name(s) containing neighbor indices.
            numeric_cols: Numeric columns to aggregate.

        Returns:
            A SparkDF with aggregated matched features suffixed with '_matched'.
        """
        neighbors_cols = Adapter.to_list(neighbors_cols)
        numeric_cols = Adapter.to_list(numeric_cols)

        t_data: SparkDF = data[numeric_cols].raw_data.to_spark(index_col="index")
        indexes: SparkDF = data[neighbors_cols].raw_data.to_spark(index_col="index")
        working_columns = [col for col in indexes.columns if col != "index"]

        return (
            indexes.select(
                F.col("index").alias("initial_index"),
                F.explode(F.array(*working_columns).alias("list_indexes")).alias(
                    "index"
                ),
            )
            .join(other=t_data, on="index")
            .groupBy("initial_index")
            .agg(
                *([F.count("*").alias("_ate_match_count")] if count_matches else []),
                *[
                    F.mean(col).alias(col + "_matched")
                    for col in t_data.columns
                    if col != "index"
                ],
            )
        )

    @classmethod
    def prepare_data(cls, data: Dataset) -> tuple[Dataset]:
        """Public wrapper for data preparation, returning Dataset objects.

        Args:
            data: The input dataset.

        Returns:
            A tuple containing the neighbor indices Dataset and the matched data Dataset.
        """
        neighbors_cols, numeric_cols = cls._extract_info(data)
        matched_data = cls._prepare_data(
            data=data, neighbors_cols=neighbors_cols, numeric_cols=numeric_cols
        )
        matched = cls.result_to_dataset(
            checkpoint_spark_frame(matched_data).pandas_api(index_col="initial_index"),
            roles={},
            small=False,
        )
        matched.index.name = None

        indexes = data[neighbors_cols]

        return indexes, matched

    def _calc_coefs(self, data: SparkDF, groups: tuple) -> np.ndarray:
        """Fit a separate Spark LinearRegression model for each recipient group.

        Args:
            data: SparkDF containing matched features and targets.
            groups: Group values in the order used to compute bias.

        Returns:
            A numpy array of shape (2, n_features) with coefficients for both groups.
        """
        features = [col + "_matched" for col in self.features]
        labels = self.target_field + "_matched"
        assembler = VectorAssembler(inputCols=features, outputCol="_features")
        lr = LinearRegression(
            featuresCol="_features",
            labelCol=labels,
            regParam=MatchingConfig.BIAS_REG_PARAM,
        )

        weights = []
        for group in groups:
            fit_data = data.where(F.col(self.group_field) == group).select(
                labels, *features
            )
            model = lr.fit(assembler.transform(fit_data))
            weights.append(model.coefficients.toArray())
        return np.array(weights)

    def _calc_bias(
        self,
        data: SparkDF,
        coefficients_1: np.ndarray,
        coefficients_2: np.ndarray,
        groups: tuple,
    ) -> SparkDF:
        """Compute bias adjustments using Spark SQL expressions.

        Applies conditional logic based on group membership to calculate the
        dot product of feature differences and regression coefficients.

        Args:
            data: SparkDF with original and matched features.
            coefficients_1: Coefficients for the control group.
            coefficients_2: Coefficients for the treatment group.
            groups: Group values in coefficient order.

        Returns:
            A SparkDF containing 'index', 'bias', and 'matched_target' columns.
        """
        group_1, group_2 = groups
        initial_data = data.withColumn(
            "bias",
            F.when(
                F.col(self.group_field) == group_1,
                sum(
                    [
                        (F.col(col + "_matched") - F.col(col)) * coefficients_1[idx]
                        for idx, col in enumerate(self.features)
                    ]
                ),
            )
            .when(
                F.col(self.group_field) == group_2,
                sum(
                    [
                        (F.col(col + "_matched") - F.col(col)) * coefficients_2[idx]
                        for idx, col in enumerate(self.features)
                    ]
                ),
            )
            .otherwise(0),
        )

        final_data = initial_data.select(
            F.col("initial_index").alias("index"),
            F.col("bias"),
            F.col(self.target_field + "_matched").alias("matched_target"),
        )
        return final_data

    def _ate_variance(self, data, groups, neighbors):
        """Accumulate own and donor contributions before squaring each outcome weight."""
        features = [f"{c}_matched" for c in self.features]
        columns = [*features, *self.features, self.target_field]
        weights = []
        residuals = []
        for sign, group in zip((-1, 1), groups):
            params = _spark_parameters(
                data.where(F.col(self.group_field) == group), columns, sign
            )
            if params is None:
                _warn_unavailable()
                return None
            mean, direction, slopes, df_scale = params
            h = sum(
                (F.col(c) - float(m)) * float(v)
                for c, m, v in zip(features, mean, direction)
            )
            fitted = sum(
                (F.col(c) - float(m)) * float(v)
                for c, m, v in zip(self.features, mean[len(features) : -1], slopes)
            )
            weights.append((h - sign) / F.col("_ate_match_count"))
            residuals.append(
                (F.col(self.target_field) - float(mean[-1]) - fitted) * float(df_scale)
            )
        first = F.col(self.group_field) == groups[0]
        # Position zero is the recipient's own outcome; remaining positions are donors.
        sources = data.select(
            F.array("initial_index", *neighbors).alias("indices"),
            self.group_field,
            F.when(first, -1.0).otherwise(1.0).alias("own"),
            F.when(first, weights[0]).otherwise(weights[1]).alias("pair_weight"),
            F.when(first, residuals[0]).otherwise(residuals[1]).alias("residual"),
        )
        edges = sources.select(
            self.group_field,
            "own",
            "pair_weight",
            "residual",
            F.posexplode("indices").alias("position", "donor_id"),
        )
        is_own = F.col("position") == 0
        donors = edges.groupBy("donor_id").agg(
            F.sum(F.when(is_own, F.col("own")).otherwise(F.col("pair_weight"))).alias(
                "weight"
            ),
            F.first(F.when(is_own, F.col(self.group_field)), ignorenulls=True).alias(
                "arm"
            ),
            F.max(F.when(is_own, F.col("residual"))).alias("noise"),
        )
        stats = (
            donors.where(F.col("arm").isNotNull())
            .groupBy("arm")
            .agg(
                F.count("*").alias("n"),
                F.var_samp("noise").alias("sigma2"),
                F.sum(F.col("weight") ** 2).alias("sum_sq"),
            )
            .collect()
        )
        return (
            sum(row.sigma2 * row.sum_sq for row in stats)
            / sum(row.n for row in stats) ** 2
        )

    def _fit(self, data: Dataset, ate_inference: bool):
        """Execute the full distributed bias estimation pipeline.

        Handles caching, model fitting, and bias computation across Spark
        partitions, ensuring resources are properly released after execution.

        Args:
            data: The input dataset with matched indices and features.
            ate_inference: Also compute the conditional ATE variance.

        Returns:
            Bias columns and an optional scalar conditional ATE variance.
        """
        storage_level = data.get_storage_level() or "MEMORY_AND_DISK"
        self._set_columns(data)
        neighbors_cols, numeric_cols = self._extract_info(data)
        self.features = [
            col
            for col in numeric_cols
            if col != self.group_field and col != self.target_field
        ]

        inference = (
            ate_inference and bool(self.features) and MatchingConfig.BIAS_REG_PARAM == 0
        )
        if ate_inference and MatchingConfig.BIAS_REG_PARAM != 0:
            warnings.warn(
                "Regularized Spark Bias uses the original matching variance.",
                RuntimeWarning,
                stacklevel=2,
            )
        matched_data = self._prepare_data(
            data=data,
            neighbors_cols=neighbors_cols,
            numeric_cols=numeric_cols,
            count_matches=inference,
        )
        initial_data: SparkDF = data[
            [*numeric_cols, self.group_field, *(neighbors_cols if inference else [])]
        ].raw_data.to_spark(index_col="initial_index")
        initial_data = initial_data.join(
            matched_data, on="initial_index", how="left" if inference else "inner"
        ).persist(self.STORAGE_DICT[storage_level])
        try:
            fit_data = (
                initial_data.where(F.col("_ate_match_count").isNotNull())
                if inference
                else initial_data
            )
            # Materialize the shared cache and check whether every recipient has a match.
            if inference:
                counts = (
                    initial_data.groupBy(self.group_field)
                    .agg(
                        F.count("*").alias("n"),
                        F.count("_ate_match_count").alias("matched"),
                    )
                    .collect()
                )
                group_1, group_2, *_ = sorted(row[0] for row in counts if row.matched)
                inference = all(row.n == row.matched for row in counts)
                if not inference:
                    _warn_unavailable()
            else:
                group_1, group_2, *_ = sorted(
                    row[0]
                    for row in fit_data.select(self.group_field).distinct().collect()
                )
            groups = (group_1, group_2)
            coefficients_1, coefficients_2 = self._calc_coefs(fit_data, groups)
            variance = (
                self._ate_variance(initial_data, groups, neighbors_cols)
                if inference
                else None
            )
            final_data = self._calc_bias(
                fit_data, coefficients_1, coefficients_2, groups
            )
            final_data = checkpoint_spark_frame(final_data)
        finally:
            initial_data.unpersist()

        final_dataset = self.result_to_dataset(
            final_data.pandas_api(index_col="index"), roles={}, small=False
        )
        final_dataset.index.name = None
        return final_dataset, variance
