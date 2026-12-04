from __future__ import annotations

import re

import numpy as np

from .._spark import SparkConf, SparkDF, SparkSession
from ..config import MatchingConfig
from ..utils.matching_buckets import BucketMemory, plan_matching_buckets

_MIB = 1024**2


def _executor_slots(session: SparkSession, conf: SparkConf) -> tuple[int, int]:
    """Estimate the maximum slots on one executor and total slots in Spark.

    A task reserves `spark.task.cpus` cores. For local mode the driver runs
    the tasks. In cluster mode use configured cores or registered executors
    and reserve for the executor with the most slots. Total slots are later
    capped by the search shuffle partition count.
    """
    context = session.sparkContext
    cpus = int(conf.get("spark.task.cpus", "1"))
    master = context.master
    local = re.fullmatch(r"local(?:\[(\d+|\*)(?:,\d+)?\])?", master)
    local_cluster = re.fullmatch(r"local-cluster\[(\d+),(\d+),\d+\]", master)
    if local:
        cores = local[1] or "1"
        if cores == "*":
            cores = context._jvm.java.lang.Runtime.getRuntime().availableProcessors()
        slots = int(cores) // cpus
        total_slots = slots
    elif local_cluster:
        slots = int(local_cluster[2]) // cpus
        total_slots = int(local_cluster[1]) * slots
    else:
        cores = conf.get("spark.executor.cores", "")
        if not cores:
            # Standalone can assign all worker cores without setting executor.cores.
            summaries = context._jsc.sc().statusStore().executorList(True).iterator()
            active_slots = []
            while summaries.hasNext():
                executor = summaries.next()
                if executor.id() != "driver" and executor.totalCores() >= cpus:
                    active_slots.append(executor.totalCores() // cpus)
            if active_slots:
                return max(active_slots), sum(active_slots)
            cores = str(max(cpus, context.defaultParallelism))
        slots = int(cores) // cpus
        executors = int(conf.get("spark.executor.instances", "0"))
        if conf.get("spark.dynamicAllocation.enabled", "false").lower() == "true":
            executors = max(
                executors,
                int(conf.get("spark.dynamicAllocation.initialExecutors", "0")),
                int(conf.get("spark.dynamicAllocation.minExecutors", "0")),
            )
        total_slots = (
            executors * slots
            if executors
            else max(slots, context.defaultParallelism // cpus)
        )

    if slots < 1:
        raise ValueError("Scala Matching requires at least one task slot per executor.")
    return slots, total_slots


def _automatic_memory_budgets(
    session: SparkSession, conf: SparkConf
) -> tuple[int, int]:
    """Estimate heap and native budgets in bytes for one executor.

    Use the actual driver JVM heap in local mode and the configured executor
    heap in cluster mode. Derive the native estimate from Spark's memory
    overhead setting or its defaults. Apply the Matching budget share to
    leave room for Spark and other consumers.
    """
    context = session.sparkContext
    master = context.master
    if master == "local" or master.startswith("local["):
        heap_bytes = context._jvm.java.lang.Runtime.getRuntime().maxMemory()
        prefix = "spark.driver."
    else:
        heap_bytes = conf._jconf.getSizeAsMb("spark.executor.memory", "1g") * _MIB
        prefix = "spark.executor."

    overhead_key = prefix + "memoryOverhead"
    if conf.get(overhead_key, ""):
        overhead_mib = conf._jconf.getSizeAsMb(overhead_key)
    else:
        default_factor = (
            conf.get("spark.kubernetes.memoryOverheadFactor", "0.40")
            if master.startswith("k8s://")
            else "0.10"
        )
        factor = float(conf.get(prefix + "memoryOverheadFactor", default_factor))
        overhead_mib = max(384, int(heap_bytes / _MIB * factor))
    fraction = MatchingConfig.FAISS_BUCKET_MEMORY_FRACTION
    if not 0 < fraction <= 1:
        raise ValueError("FAISS_BUCKET_MEMORY_FRACTION must be in (0, 1].")
    return int(heap_bytes * fraction), int(overhead_mib * _MIB * fraction)


class SparkShuffleMatching:
    """Py4J adapter for Spark's optional Scala shuffle matching stages."""

    def __init__(self, session: SparkSession, batch_size: int, threads: int):
        from py4j.protocol import Py4JJavaError

        if batch_size < 1 or threads < 1:
            raise ValueError(
                "Scala shuffle matching requires positive batch and thread counts."
            )
        self._jvm = session.sparkContext._jvm.hypex.matching.ShuffleMatching
        try:
            self._jvm.validate(threads)
        except (TypeError, Py4JJavaError) as error:
            raise RuntimeError(
                "Scala shuffle matching requires the HypEx JAR and FAISS JNI library. "
                "See jvm/spark-matching/README.md for build and Spark settings."
            ) from error

        self._session = session
        self._batch_size = batch_size
        self._threads = threads
        self._centroids = None

    def set_centroids(self, centroids: np.ndarray) -> None:
        self.close()
        values = np.asarray(centroids, dtype="<f4", order="C")
        self._dimension = values.shape[1]
        self._centroids = self._jvm.broadcastCentroids(
            self._session._jsparkSession, bytearray(values.tobytes()), self._dimension
        )

    def route_donors(self, data: SparkDF) -> SparkDF:
        result = self._jvm.routeDonors(
            data._jdf, self._centroids, self._dimension, self._batch_size, self._threads
        )
        return SparkDF(result, self._session)

    def route_queries(self, data: SparkDF, probes: int) -> SparkDF:
        result = self._jvm.routeQueries(
            data._jdf,
            self._centroids,
            self._dimension,
            probes,
            self._batch_size,
            self._threads,
        )
        return SparkDF(result, self._session)

    def search_pairs(self, control: SparkDF, test: SparkDF, k: int) -> SparkDF:
        result = self._jvm.searchPairs(
            control._jdf, test._jdf, k, self._batch_size, self._threads
        )
        return SparkDF(result, self._session)

    def plan_buckets(
        self, donors: dict[int, int], queries: dict[int, int], k: int
    ) -> dict[int, tuple[int, int]]:
        """Plan bucket counts on the driver from the routed centroid counts.

        Divide the automatic or overridden executor budgets by its task
        slots. Use the smaller of total slots and initial shuffle partitions
        as the stage parallelism. The utility returns `(bD, bQ)` per donor
        centroid for a search returning up to `k` neighbors per query.
        """
        session = self._session
        conf = session.sparkContext.getConf()
        slots, total_slots = _executor_slots(session, conf)
        heap_bytes, native_bytes = _automatic_memory_budgets(session, conf)
        heap_mib = MatchingConfig.FAISS_BUCKET_HEAP_MIB_PER_EXECUTOR
        native_mib = MatchingConfig.FAISS_BUCKET_NATIVE_MIB_PER_EXECUTOR
        total_mib = MatchingConfig.FAISS_BUCKET_TOTAL_MIB_PER_EXECUTOR
        memory = BucketMemory(
            heap_bytes=(heap_bytes if heap_mib is None else heap_mib * _MIB) // slots,
            native_bytes=(native_bytes if native_mib is None else native_mib * _MIB)
            // slots,
            dimensions=self._dimension,
            neighbors=k,
            donor_batch_size=self._batch_size,
            row_overhead_bytes=MatchingConfig.FAISS_BUCKET_ROW_OVERHEAD_BYTES,
            index_capacity_factor=MatchingConfig.FAISS_BUCKET_INDEX_CAPACITY_FACTOR,
            total_bytes=None if total_mib is None else total_mib * _MIB // slots,
        )

        partitions = session.conf.get("spark.sql.shuffle.partitions")
        if (
            session.conf.get("spark.sql.adaptive.enabled").lower() == "true"
            and session.conf.get(
                "spark.sql.adaptive.coalescePartitions.enabled"
            ).lower()
            == "true"
        ):
            partitions = session.conf.get(
                "spark.sql.adaptive.coalescePartitions.initialPartitionNum", partitions
            )
        return plan_matching_buckets(
            donors,
            queries,
            memory=memory,
            parallelism=min(total_slots, int(partitions)),
            work_factor=MatchingConfig.FAISS_BUCKET_WORK_FACTOR,
            work_limit=MatchingConfig.FAISS_BUCKET_WORK_LIMIT,
        )

    def close(self) -> None:
        if self._centroids is not None:
            self._centroids.destroy()
            self._centroids = None
