"""Run only with PySpark installed. An Any alias fails these assertions."""

from pyspark.sql import Column, DataFrame
from typing_extensions import assert_type

from hypex._spark import F, SparkSession


def check_spark(session: SparkSession) -> None:
    assert_type(F.col("x"), Column)
    assert_type(session.range(1), DataFrame)
