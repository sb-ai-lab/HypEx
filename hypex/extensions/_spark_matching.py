from __future__ import annotations

import numpy as np

from .._spark import SparkDF, SparkSession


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

    def close(self) -> None:
        if self._centroids is not None:
            self._centroids.destroy()
            self._centroids = None
