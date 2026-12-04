from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hypex.config import MatchingConfig
from hypex.extensions._spark_matching import (
    SparkShuffleMatching,
    _automatic_memory_budgets,
    _executor_slots,
)
from hypex.utils.matching_buckets import BucketMemory, choose_buckets


def _bucket_memory(heap, native, *, dimensions, neighbors, total=None):
    return BucketMemory(
        heap,
        native,
        dimensions=dimensions,
        neighbors=neighbors,
        donor_batch_size=2,
        row_overhead_bytes=64,
        index_capacity_factor=2,
        total_bytes=total,
    )


@pytest.mark.parametrize(
    "budgets", [(160, 140, None), (250, 200, 270), (1000, 1000, None)]
)
def test_bucket_planner_matches_exhaustive_minimum(budgets):
    heap, native, total = budgets
    memory = _bucket_memory(heap, native, dimensions=3, neighbors=3, total=total)
    for donors, queries, work in product(range(1, 12), range(1, 9), (1, 4, 10, 50)):
        candidates = []
        for donor_buckets, query_buckets in product(
            range(1, donors + 1), range(1, queries + 1)
        ):
            x = (donors + donor_buckets - 1) // donor_buckets
            y = (queries + query_buckets - 1) // query_buckets
            if x * y <= work and y <= memory.query_limit(x):
                shuffle = donors * query_buckets + queries * donor_buckets
                candidates.append((shuffle, donor_buckets, query_buckets))
        assert choose_buckets(donors, queries, work, memory) == min(candidates)[1:]


def test_bucket_planner_rejects_an_impossible_memory_budget():
    memory = _bucket_memory(1, 1, dimensions=3, neighbors=1)
    assert choose_buckets(16, 0, 100, memory) == (1, 1)
    with pytest.raises(ValueError, match="cannot fit one pair"):
        choose_buckets(16, 4, 100, memory)


def test_bucket_planner_splits_queries_to_fit_the_whole_donor_index():
    memory = _bucket_memory(1024, 10_000, dimensions=1, neighbors=1)
    assert memory.query_limit(8) == 10
    assert choose_buckets(8, 20, 1000, memory) == (1, 2)


def test_scala_bucket_plan_reads_matching_config(monkeypatch):
    options = {
        "spark.sql.shuffle.partitions": "16",
        "spark.sql.adaptive.enabled": "true",
        "spark.sql.adaptive.coalescePartitions.enabled": "true",
        "spark.sql.adaptive.coalescePartitions.initialPartitionNum": "4",
    }
    runtime = Mock()
    runtime.maxMemory.return_value = 1024**3
    jvm = Mock()
    jvm.java.lang.Runtime.getRuntime.return_value = runtime
    session = SimpleNamespace(
        conf=options,
        sparkContext=SimpleNamespace(master="local[8]", getConf=dict, _jvm=jvm),
    )
    adapter = SimpleNamespace(_session=session, _dimension=1, _batch_size=2)

    def plan():
        return SparkShuffleMatching.plan_buckets(
            adapter, {0: 16_000, 1: 400}, {0: 4000}, 1
        )

    assert _automatic_memory_budgets(session, {}) == (256 * 1024**2, 96 * 1024**2)
    assert plan() == {0: (2, 1), 1: (1, 1)}
    monkeypatch.setattr(MatchingConfig, "FAISS_BUCKET_WORK_FACTOR", 1)
    assert plan() == {0: (4, 1), 1: (1, 1)}
    monkeypatch.setattr(MatchingConfig, "FAISS_BUCKET_WORK_LIMIT", 8_000_000)
    assert plan() == {0: (4, 2), 1: (1, 1)}


@pytest.mark.parametrize(
    ("master", "settings", "native_mib"),
    [
        ("yarn", {}, 102),
        ("k8s://spark", {}, 409),
        ("k8s://spark", {"spark.kubernetes.memoryOverheadFactor": "0.20"}, 204),
        ("yarn", {"spark.executor.memoryOverhead": "768m"}, 192),
    ],
)
def test_automatic_memory_budgets_use_executor_configuration(
    master, settings, native_mib
):
    conf = Mock()
    conf.get.side_effect = settings.get
    sizes = {"spark.executor.memory": 4096, "spark.executor.memoryOverhead": 768}
    conf._jconf.getSizeAsMb.side_effect = lambda key, default=None: sizes[key]
    session = SimpleNamespace(sparkContext=SimpleNamespace(master=master))
    heap, native = _automatic_memory_budgets(session, conf)
    assert heap == 1024**3
    assert native // 1024**2 == native_mib


def test_executor_slots_use_registered_executors_without_configured_cores():
    summary = Mock()
    summary.hasNext.side_effect = [True, True, True, False]
    executors = [Mock(), Mock(), Mock()]
    for executor, executor_id, cores in zip(
        executors, ["driver", "1", "2"], [16, 4, 6]
    ):
        executor.id.return_value = executor_id
        executor.totalCores.return_value = cores
    summary.next.side_effect = executors
    context = Mock()
    context.master = "spark://master:7077"
    context._jsc.sc().statusStore().executorList(True).iterator.return_value = summary

    assert _executor_slots(
        SimpleNamespace(sparkContext=context), {"spark.task.cpus": "2"}
    ) == (3, 5)
