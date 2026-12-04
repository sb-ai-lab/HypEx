import os

import numpy as np
import pytest

from hypex.config import MatchingConfig
from hypex.dataset import Dataset, FeatureRole
from hypex.extensions._spark_matching import SparkShuffleMatching
from hypex.extensions.faiss import SparkFaissExtension
from hypex.utils import BackendsEnum

pytestmark = [
    pytest.mark.spark,
    pytest.mark.skipif(
        os.environ.get("HYPEX_TEST_SCALA_MATCHING") != "1",
        reason="requires the Scala matching JAR and native FAISS library",
    ),
]


def test_scala_routes_and_searches_same_neighbors(spark_session):
    centroids = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32)
    schema = "index long, _features array<float>"
    donors = spark_session.createDataFrame(
        [(100, [0.0, 0.0]), (101, [1.0, 0.0]), (200, [10.0, 0.0])], schema
    )
    queries = spark_session.createDataFrame(
        [(1, [0.2, 0.0]), (2, [9.7, 0.0]), (3, [3.0, 0.0])], schema
    ).coalesce(1)
    extension = SparkFaissExtension(n_neighbors=2)
    extension._centroids = centroids
    scala = SparkShuffleMatching(spark_session, batch_size=2, threads=1)
    scala.set_centroids(centroids)

    def assert_routing(actual, expected):
        assert actual.orderBy("index").collect() == expected.orderBy("index").collect()
        assert "MapInPandas" not in actual._jdf.queryExecution().executedPlan().toString()

    def buckets(data):
        return data.selectExpr(
            "cast(0 as bigint) as _cluster",
            "cast(0 as int) as c_buckets",
            "cast(0 as int) as t_buckets",
            "index",
            "_features",
        )

    try:
        assert_routing(scala.route_donors(donors), extension._route_donors_python(donors))
        assert_routing(
            scala.route_queries(queries, 2), extension._route_queries_python(queries, 2)
        )
        for k in (1, 2, 5):
            extension.n_neighbors = k
            expected, broadcast = extension._search_cluster_pairs(
                buckets(donors), buckets(queries)
            )
            actual = scala.search_pairs(buckets(donors), buckets(queries), k)
            try:
                expected_rows = expected.orderBy("index", "nids").collect()
                actual_rows = actual.orderBy("index", "nids").collect()
                assert [(row["index"], row.nids) for row in actual_rows] == [
                    (row["index"], row.nids) for row in expected_rows
                ]
                np.testing.assert_allclose(
                    [row.dists for row in actual_rows], [row.dists for row in expected_rows]
                )
                plan = actual._jdf.queryExecution().executedPlan().toString()
                assert "FlatMapCoGroupsInPandas" not in plan
            finally:
                broadcast.destroy()
        assert not scala.search_pairs(buckets(donors), buckets(queries.limit(0)), 2).take(1)
    finally:
        scala.close()


@pytest.mark.parametrize(
    ("trainer", "extra_donors", "expected_centers"),
    [
        ("sklearn", [], 1),
        ("spark.ml", [], 1),
        ("spark.ml", [float(i) for i in range(20, 36)], 2),
    ],
)
def test_scala_predict_keeps_the_fitted_mode(
    spark_session, monkeypatch, trainer, extra_donors, expected_centers
):
    spark_session = spark_session.newSession()
    if trainer == "sklearn":
        monkeypatch.setattr(MatchingConfig, "FAISS_BUCKET_WORK_LIMIT", 2)
        build_frames = SparkFaissExtension._build_shuffled_frames

        def verify_adaptive_buckets(extension, session, buckets):
            assert buckets == {0: (2, 2)}
            return build_frames(extension, session, buckets)

        monkeypatch.setattr(
            SparkFaissExtension, "_build_shuffled_frames", verify_adaptive_buckets
        )

    def dataset(values):
        frame = spark_session.createDataFrame(
            list(enumerate(values)), "row_id long, x double"
        ).pandas_api(index_col="row_id")
        return Dataset(
            roles={"x": FeatureRole()},
            data=frame,
            backend=BackendsEnum.spark,
            session=spark_session,
        )

    control = dataset([0.0, 1.0, 4.0, 8.0, *extra_donors])
    queries = dataset([1.1, 7.9])

    monkeypatch.setattr(MatchingConfig, "FAISS_FIT_MODE", "scala")
    monkeypatch.setattr(MatchingConfig, "FAISS_SCALA_KMEANS_BACKEND", trainer)
    with SparkFaissExtension() as extension:
        extension.calc(control, mode="fit")
        assert extension._centroids.shape == (expected_centers, 1)
        assert extension._centroids.dtype == np.float32
        monkeypatch.setattr(MatchingConfig, "FAISS_FIT_MODE", "full")
        matches = extension.calc(control, queries, mode="predict")
    assert matches.raw_data.to_pandas().sort_index().iloc[:, 0].tolist() == [1, 3]
