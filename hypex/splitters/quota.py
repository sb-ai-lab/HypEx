from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
from typing import Sequence

import pandas as pd

from .._spark import spark
from ..dataset import Dataset
from ..dataset.backends import PandasDataset, SparkDataset

_QUOTA_COLUMNS = ("cnt1", "cnt2", "p1", "p2", "ratio", "argm", "goal", "quota")


@dataclass(frozen=True)
class QuotaSampleResult:
    """The selected pool rows, per-stratum quota diagnostics, and scale factor."""

    sample: Dataset
    quotas: Dataset
    scale: float


def quota_sample(
    reference: Dataset,
    pool: Dataset,
    *,
    strata: Sequence[str],
    id_column: str,
    priority_column: str | None = None,
    anchor_rank: int = 1,
    random_state: int = 17,
) -> QuotaSampleResult:
    """Select pool rows using quotas scaled to a reference distribution.

    The inputs must use the same backend and have nonempty, non-null stratum
    keys of compatible types. The pool ID must be unique and non-null. When
    specified, the priority column must contain only 0 and 1 (or booleans).

    The anchor is the one-based ``anchor_rank`` among strata with pool rows,
    ordered by descending ``p1 / p2`` and then ascending stratum keys. Both
    frequencies use the total reference size as their denominator, and ``p1``
    uses a count of one for strata absent from the reference. The anchor takes
    every available row. Other available strata receive the scaled target
    truncated to an integer and bounded by one and their pool count.

    Sampling gives priority to rows marked 1. Pandas restarts sampling with
    ``random_state`` in each stratum. Spark orders rows by the seeded ID hash
    and then the ID within each priority level. The sample preserves the pool
    index and roles. The quotas contain the union of stratum keys, the two
    counts and frequencies, the ratio, available rank, unrounded goal, and
    selected row count. The ratio and rank are missing for reference-only strata.
    """
    if not isinstance(reference, Dataset) or not isinstance(pool, Dataset):
        raise TypeError("reference and pool must be Dataset instances")
    if reference.backend_type != pool.backend_type:
        raise ValueError("reference and pool must use the same backend")
    if isinstance(strata, str):
        raise ValueError("strata must be a nonempty sequence of column names")
    keys = list(strata)
    if not keys or any(not isinstance(key, str) for key in keys):
        raise ValueError("strata must be a nonempty sequence of column names")
    if len(set(keys)) != len(keys):
        raise ValueError("strata must contain distinct column names")
    if set(keys).intersection(_QUOTA_COLUMNS):
        raise ValueError("stratum names must differ from the quota diagnostic columns")
    if not isinstance(id_column, str):
        raise TypeError("id_column must be a column name")
    if priority_column is not None and not isinstance(priority_column, str):
        raise TypeError("priority_column must be a column name or None")
    if isinstance(anchor_rank, bool) or not isinstance(anchor_rank, Integral):
        raise ValueError("anchor_rank must be a positive integer")
    if anchor_rank < 1:
        raise ValueError("anchor_rank must be a positive integer")
    if isinstance(random_state, bool) or not isinstance(random_state, Integral):
        raise ValueError("random_state must be an integer")
    if not 0 <= random_state < 2**32:
        raise ValueError("random_state must be between 0 and 2**32 - 1")

    pool_fields = [*keys, id_column]
    if priority_column is not None:
        pool_fields.append(priority_column)
    for name, dataset, fields in (
        ("reference", reference, keys),
        ("pool", pool, pool_fields),
    ):
        columns = list(dataset.columns)
        for field in fields:
            if columns.count(field) != 1:
                raise ValueError(f"{name} must have exactly one column named {field!r}")

    if isinstance(pool.backend_data, PandasDataset):
        return _sample_pandas(
            reference,
            pool,
            keys,
            id_column,
            priority_column,
            int(anchor_rank),
            int(random_state),
        )
    return _sample_spark(
        reference,
        pool,
        keys,
        id_column,
        priority_column,
        int(anchor_rank),
        int(random_state),
    )


def _pandas_keys(dataset: Dataset, keys: list[str]) -> pd.DataFrame:
    frame = dataset.raw_data[keys].reset_index(drop=True)
    labels = dataset.labels_dict
    for key in keys:
        if key in labels:
            frame[key] = frame[key].replace(labels[key])
        if isinstance(frame[key].dtype, pd.CategoricalDtype):
            frame[key] = frame[key].astype(object)
    return frame


def _sample_pandas(
    reference: Dataset,
    pool: Dataset,
    keys: list[str],
    id_column: str,
    priority_column: str | None,
    anchor_rank: int,
    random_state: int,
) -> QuotaSampleResult:
    ref_keys = _pandas_keys(reference, keys)
    pool_keys = _pandas_keys(pool, keys)
    if ref_keys.empty or pool_keys.empty:
        raise ValueError("reference and pool must be nonempty")
    if ref_keys.isna().any().any() or pool_keys.isna().any().any():
        raise ValueError("stratum keys must be non-null")
    integer_keys = []
    for key in keys:
        ref_kind = pd.api.types.infer_dtype(ref_keys[key])
        pool_kind = pd.api.types.infer_dtype(pool_keys[key])
        if ref_kind != pool_kind or ref_kind == "mixed-integer-float":
            raise ValueError(f"incompatible stratum key types for {key!r}")
        if ref_kind == "integer" and ref_keys[key].dtype != pool_keys[key].dtype:
            integer_keys.append(key)

    pool_frame = pool.raw_data
    ids = pool_frame[id_column]
    if ids.isna().any() or not ids.is_unique:
        raise ValueError("pool IDs must be unique and non-null")
    if priority_column is not None and (
        priority_column in pool.labels_dict
        or not pool_frame[priority_column].isin([0, 1]).all()
    ):
        raise ValueError("priority_column must contain only 0 and 1")

    # Group positions separately from the pool index, which may contain duplicates.
    group_pool = pool_keys.groupby(keys, observed=True, sort=True)
    cnt1 = (
        ref_keys.groupby(keys, observed=True)
        .size()
        .astype("Int64")
        .reset_index(name="cnt1")
    )
    cnt2 = group_pool.size().astype("Int64").reset_index(name="cnt2")
    # Joining signed and unsigned integer keys via a float can merge distinct strata.
    for key in integer_keys:
        cnt1[key] = cnt1[key].astype(object)
        cnt2[key] = cnt2[key].astype(object)
    quotas = cnt1.merge(cnt2, how="outer", on=keys).fillna({"cnt1": 0, "cnt2": 0})
    norm = len(ref_keys)
    quotas["p1"] = quotas["cnt1"].clip(lower=1).astype(float) / norm
    quotas["p2"] = quotas["cnt2"].astype(float) / norm
    quotas["ratio"] = quotas["p1"] / quotas["p2"].where(quotas["cnt2"] > 0)
    quotas = quotas.sort_values(
        ["ratio", *keys], ascending=[False, *([True] * len(keys))]
    )
    available = int(quotas["cnt2"].gt(0).sum())
    if anchor_rank > available:
        raise ValueError("anchor_rank exceeds the number of strata with pool rows")

    quotas["argm"] = pd.array(range(1, len(quotas) + 1), dtype="Int64")
    quotas["argm"] = quotas["argm"].where(quotas["cnt2"] > 0)
    anchor = quotas.iloc[anchor_rank - 1]
    scale = float(anchor["cnt2"] / anchor["p1"])
    quotas["goal"] = scale * quotas["p1"]
    quotas["quota"] = (
        quotas["goal"].clip(lower=1).clip(upper=quotas["cnt2"]).astype("int64")
    )
    quotas.loc[anchor.name, "quota"] = anchor["cnt2"]

    selected = []
    for *key_values, quota in quotas.loc[
        quotas["quota"] > 0, [*keys, "quota"]
    ].itertuples(index=False, name=None):
        group_key = key_values[0] if len(keys) == 1 else tuple(key_values)
        group = pool_frame.iloc[group_pool.indices[group_key]]
        if priority_column is None:
            selected.append(group.sample(n=quota, random_state=random_state))
            continue
        priority_mask = group[priority_column].eq(1)
        preferred = group[priority_mask]
        if len(preferred) >= quota:
            selected.append(preferred.sample(n=quota, random_state=random_state))
        else:
            remaining = group[~priority_mask].sample(
                n=quota - len(preferred), random_state=random_state
            )
            selected.extend([preferred, remaining])

    sample_backend = PandasDataset(data=pd.concat(selected))
    sample_backend._labels_dict = deepcopy(pool.labels_dict)
    sample = pool._from_derived_backend(sample_backend, pool.roles)
    return QuotaSampleResult(
        sample, Dataset(roles={}, data=quotas.reset_index(drop=True)), scale
    )


def _spark_index_aliases(pool: Dataset) -> list[str]:
    used = {str(column).casefold() for column in pool.columns}
    aliases = []
    for level in range(pool.raw_data.index.nlevels):
        alias = f"_hypex_quota_index_{level}"
        while alias.casefold() in used:
            alias += "_"
        aliases.append(alias)
    return aliases


def _sample_spark(
    reference: Dataset,
    pool: Dataset,
    keys: list[str],
    id_column: str,
    priority_column: str | None,
    anchor_rank: int,
    random_state: int,
) -> QuotaSampleResult:
    from pyspark.sql import Window
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    index_aliases = _spark_index_aliases(pool)
    pool_columns = list(pool.columns)
    ref_frame = reference.raw_data.spark.frame()
    pool_frame = pool.raw_data.spark.frame(index_aliases)
    # Use internal column names for SQL joins and window expressions. Reassign
    # the public labels after constructing the pandas-on-Spark view.
    column_aliases = {
        column: f"_quota_source_{i}" for i, column in enumerate(pool_columns)
    }
    data_aliases = list(column_aliases.values())
    pool_frame = pool_frame.toDF(*index_aliases, *data_aliases)
    key_aliases = [column_aliases[key] for key in keys]
    ref_frame = ref_frame.select(
        *(
            F.col(f"`{key.replace('`', '``')}`").alias(alias)
            for key, alias in zip(keys, key_aliases)
        )
    )
    id_alias = column_aliases[id_column]
    priority_alias = (
        column_aliases[priority_column] if priority_column is not None else None
    )

    for key, alias in zip(keys, key_aliases):
        ref_type = ref_frame.schema[alias].dataType
        pool_type = pool_frame.schema[alias].dataType
        if not isinstance(ref_type, T.AtomicType) or not isinstance(
            pool_type, T.AtomicType
        ):
            raise ValueError(f"stratum key {key!r} must have a scalar Spark type")
        both_integral = isinstance(ref_type, T.IntegralType) and isinstance(
            pool_type, T.IntegralType
        )
        float_types = (T.FloatType, T.DoubleType)
        both_floating = isinstance(ref_type, float_types) and isinstance(
            pool_type, float_types
        )
        if ref_type != pool_type and not (both_integral or both_floating):
            raise ValueError(f"incompatible stratum key types for {key!r}")

    norm = _validate_spark_frame(ref_frame, key_aliases)
    pool_size = _validate_spark_frame(pool_frame, key_aliases, id_alias, priority_alias)
    if anchor_rank > pool_size:
        raise ValueError("anchor_rank exceeds the number of strata with pool rows")
    quotas = (
        ref_frame.groupBy(*key_aliases)
        .agg(F.count("*").alias("cnt1"))
        .join(
            pool_frame.groupBy(*key_aliases).agg(F.count("*").alias("cnt2")),
            key_aliases,
            "full",
        )
        .fillna(0, subset=["cnt1", "cnt2"])
        .withColumn("p1", F.greatest(F.col("cnt1"), F.lit(1)) / norm)
        .withColumn("p2", F.col("cnt2") / norm)
        .withColumn("ratio", F.when(F.col("cnt2") > 0, F.col("p1") / F.col("p2")))
    )
    order = [F.col("ratio").desc_nulls_last(), *[F.col(key) for key in key_aliases]]
    anchor = (
        quotas.where(F.col("cnt2") > 0).orderBy(*order).offset(anchor_rank - 1).first()
    )
    if anchor is None:
        raise ValueError("anchor_rank exceeds the number of strata with pool rows")
    scale = float(anchor["cnt2"] / anchor["p1"])
    is_anchor = F.lit(True)
    for alias in key_aliases:
        is_anchor = is_anchor & (F.col(alias) == F.lit(anchor[alias]))
    quotas = quotas.withColumn("goal", F.lit(scale) * F.col("p1")).withColumn(
        "quota",
        F.when(is_anchor | (F.col("goal") >= F.col("cnt2")), F.col("cnt2")).otherwise(
            F.greatest(F.lit(1), F.col("goal").cast("long"))
        ),
    )

    row_order = [F.xxhash64(F.lit(random_state), F.col(id_alias)), F.col(id_alias)]
    if priority_alias is not None:
        row_order.insert(0, F.col(priority_alias).desc())
    row_window = Window.partitionBy(*key_aliases).orderBy(*row_order)
    sample_frame = (
        pool_frame.join(quotas.select(*key_aliases, "quota"), key_aliases)
        .withColumn("position", F.row_number().over(row_window))
        .where(F.col("position") <= F.col("quota"))
        .select(*index_aliases, *data_aliases)
    )
    sample_ps = sample_frame.pandas_api(index_col=index_aliases)
    sample_ps.columns = pool.raw_data.columns
    sample_ps.index.names = pool.raw_data.index.names
    sample_backend = pool.backend_data._wrap_result(sample_ps)
    sample = pool._from_derived_backend(sample_backend, pool.roles)

    ranked = quotas.withColumn(
        "argm",
        F.when(
            F.col("cnt2") > 0, F.row_number().over(Window.orderBy(*order)).cast("long")
        ),
    ).select(
        *(F.col(alias).alias(key) for key, alias in zip(keys, key_aliases)),
        *_QUOTA_COLUMNS,
    )
    quota_dataset = Dataset(
        roles={}, data=SparkDataset(ranked.pandas_api(), session=pool.session)
    )
    return QuotaSampleResult(sample, quota_dataset, scale)


def _validate_spark_frame(
    frame: spark.DataFrame,
    keys: list[str],
    id_alias: str | None = None,
    priority_alias: str | None = None,
) -> int:
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    def missing(alias: str) -> spark.Column:
        column = F.col(alias)
        if isinstance(frame.schema[alias].dataType, (T.FloatType, T.DoubleType)):
            return column.isNull() | F.isnan(column)
        return column.isNull()

    invalid_keys = F.lit(False)
    for alias in keys:
        invalid_keys = invalid_keys | missing(alias)
    checks = [
        F.count("*").alias("size"),
        F.max(invalid_keys.cast("int")).alias("invalid_keys"),
    ]
    if id_alias is not None:
        if not isinstance(frame.schema[id_alias].dataType, T.AtomicType):
            raise ValueError("pool IDs must have a scalar Spark type")
        checks.extend(
            [
                F.max(missing(id_alias).cast("int")).alias("invalid_ids"),
                F.countDistinct(id_alias).alias("unique_ids"),
            ]
        )
    if priority_alias is not None:
        priority_type = frame.schema[priority_alias].dataType
        if not isinstance(priority_type, (T.BooleanType, T.NumericType)):
            raise ValueError("priority_column must contain only 0 and 1")
        priority = F.col(priority_alias)
        valid_priority = (
            priority.isin(0, 1)
            if isinstance(priority_type, T.NumericType)
            else priority.isNotNull()
        )
        checks.append(
            F.max((~F.coalesce(valid_priority, F.lit(False))).cast("int")).alias(
                "invalid_priority"
            )
        )

    stats = frame.agg(*checks).first()
    if stats is None or not stats["size"]:
        raise ValueError("reference and pool must be nonempty")
    if stats["invalid_keys"]:
        raise ValueError("stratum keys must be non-null")
    if id_alias is not None and (
        stats["invalid_ids"] or stats["unique_ids"] != stats["size"]
    ):
        raise ValueError("pool IDs must be unique and non-null")
    if priority_alias is not None and stats["invalid_priority"]:
        raise ValueError("priority_column must contain only 0 and 1")
    return int(stats["size"])
