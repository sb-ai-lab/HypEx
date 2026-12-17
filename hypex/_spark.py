"""Internal compatibility layer for the optional PySpark dependency."""

from __future__ import annotations

from typing import Any

__all__ = [
    "PANDAS_ON_SPARK_DATAFRAME_TYPES",
    "PYSPARK_AVAILABLE",
    "PYSPARK_INSTALL_MESSAGE",
    "RDD",
    "SPARK_DATAFRAME_TYPES",
    "SPARK_SERIES_TYPES",
    "SPARK_SQL_DATAFRAME_TYPES",
    "ArrayType",
    "BooleanType",
    "Broadcast",
    "ByteType",
    "DataType",
    "DateType",
    "DecimalType",
    "DoubleType",
    "F",
    "FloatType",
    "IntegerType",
    "LinearRegression",
    "LongType",
    "PandasNotImplementedError",
    "ShortType",
    "SparkConf",
    "SparkDF",
    "SparkFiles",
    "SparkSession",
    "StorageLevel",
    "StringIndexer",
    "StringType",
    "StructField",
    "StructType",
    "TimestampType",
    "VectorAssembler",
    "ps",
    "require_pyspark",
    "spark",
]

ps: Any
spark: Any
F: Any
RDD: Any
Broadcast: Any
SparkConf: Any
SparkFiles: Any
StorageLevel: Any
StringIndexer: Any
VectorAssembler: Any
LinearRegression: Any
PandasNotImplementedError: Any
SparkDF: Any
SparkSession: Any
ArrayType: Any
BooleanType: Any
ByteType: Any
DataType: Any
DateType: Any
DecimalType: Any
DoubleType: Any
FloatType: Any
IntegerType: Any
LongType: Any
ShortType: Any
StringType: Any
StructField: Any
StructType: Any
TimestampType: Any

PYSPARK_INSTALL_MESSAGE = (
    'Spark support requires PySpark. Install it with pip install "hypex[spark]".'
)

try:
    import pyspark.pandas as ps  # type: ignore[no-redef]
    import pyspark.sql as spark  # type: ignore[no-redef]
    import pyspark.sql.functions as F  # type: ignore[no-redef]
    from pyspark import (  # type: ignore[no-redef]
        RDD,
        Broadcast,
        SparkConf,
        SparkFiles,
        StorageLevel,
    )
    from pyspark.ml.feature import (  # type: ignore[no-redef]
        StringIndexer,
        VectorAssembler,
    )
    from pyspark.ml.regression import LinearRegression  # type: ignore[no-redef]
    from pyspark.pandas.exceptions import (  # type: ignore[no-redef]
        PandasNotImplementedError,
    )
    from pyspark.sql import DataFrame as SparkDF  # type: ignore[no-redef]
    from pyspark.sql import SparkSession  # type: ignore[no-redef]
    from pyspark.sql.types import (  # type: ignore[no-redef]
        ArrayType,
        BooleanType,
        ByteType,
        DataType,
        DateType,
        DecimalType,
        DoubleType,
        FloatType,
        IntegerType,
        LongType,
        ShortType,
        StringType,
        StructField,
        StructType,
        TimestampType,
    )
except ModuleNotFoundError as exc:
    if exc.name is None or not (
        exc.name == "pyspark" or exc.name.startswith("pyspark.")
    ):
        raise

    PYSPARK_AVAILABLE = False
    ps = None
    spark = None
    F = None
    RDD = None
    Broadcast = None
    SparkConf = None
    SparkFiles = None
    StorageLevel = None
    StringIndexer = None
    VectorAssembler = None
    LinearRegression = None
    PandasNotImplementedError = NotImplementedError
    SparkDF = None
    SparkSession = None
    ArrayType = None
    BooleanType = None
    ByteType = None
    DataType = None
    DateType = None
    DecimalType = None
    DoubleType = None
    FloatType = None
    IntegerType = None
    LongType = None
    ShortType = None
    StringType = None
    StructField = None
    StructType = None
    TimestampType = None
    SPARK_SQL_DATAFRAME_TYPES: tuple[type, ...] = ()
    PANDAS_ON_SPARK_DATAFRAME_TYPES: tuple[type, ...] = ()
    SPARK_SERIES_TYPES: tuple[type, ...] = ()
else:
    PYSPARK_AVAILABLE = True
    SPARK_SQL_DATAFRAME_TYPES = (SparkDF,)
    PANDAS_ON_SPARK_DATAFRAME_TYPES = (ps.DataFrame,)
    SPARK_SERIES_TYPES = (ps.Series,)

SPARK_DATAFRAME_TYPES = SPARK_SQL_DATAFRAME_TYPES + PANDAS_ON_SPARK_DATAFRAME_TYPES


def require_pyspark() -> None:
    if not PYSPARK_AVAILABLE:
        raise ImportError(PYSPARK_INSTALL_MESSAGE)
