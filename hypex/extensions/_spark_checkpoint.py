from __future__ import annotations

import warnings

from .._spark import SparkDF


def checkpoint_spark_frame(frame: SparkDF) -> SparkDF:
    """Materialize a Spark SQL frame before wrapping it in a Dataset."""
    if frame.sparkSession.sparkContext.getCheckpointDir() is not None:
        return frame.checkpoint(eager=True)
    warnings.warn(
        "SparkContext checkpoint directory is not set. "
        "Falling back to local_checkpoint, which is NOT "
        "fault-tolerant and may fail if an executor is lost. "
        "Please set sc.setCheckpointDir('hdfs://...') for "
        "large jobs.",
        UserWarning,
        stacklevel=2,
    )
    return frame.localCheckpoint(eager=True)
