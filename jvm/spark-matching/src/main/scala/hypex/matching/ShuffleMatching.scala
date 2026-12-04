package hypex.matching

import java.nio.{ByteBuffer, ByteOrder}

import org.apache.spark.TaskContext
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions.col

object ShuffleMatching {
  final case class Feature(index: Long, _features: Seq[Float])
  final case class Bucket(_cluster: Long, c_buckets: Long, t_buckets: Long)
  final case class BucketFeature(
      _cluster: Long, c_buckets: Long, t_buckets: Long, index: Long, _features: Seq[Float]
  ) {
    def bucket: Bucket = Bucket(_cluster, c_buckets, t_buckets)
    def feature: Feature = Feature(index, _features)
  }
  final case class Donor(index: Long, _features: Seq[Float], _cluster: Long)
  final case class Query(index: Long, _features: Seq[Float], _cluster: Seq[Long])
  final case class Neighbor(index: Long, dists: Float, nids: Long)

  private final class FlatIndex(dimension: Int, threads: Int) extends AutoCloseable {
    private var handle = NativeFaiss.open(dimension, threads)
    Option(TaskContext.get()).foreach(_.addTaskCompletionListener[Unit](_ => close()))

    def add(vectors: Array[Float], size: Int): Unit = NativeFaiss.add(handle, size, vectors)

    def search(
        vectors: Array[Float], size: Int, k: Int, distances: Array[Float], labels: Array[Long]
    ): Unit = NativeFaiss.search(handle, size, vectors, k, distances, labels)

    override def close(): Unit = {
      if (handle != 0L) {
        NativeFaiss.close(handle)
        handle = 0L
      }
    }
  }

  def validate(threads: Int): Unit = {
    require(threads > 0, "FAISS thread count must be positive")
    new FlatIndex(1, threads).close()
  }

  def broadcastCentroids(
      session: SparkSession, bytes: Array[Byte], dimension: Int
  ): Broadcast[Array[Float]] = {
    require(dimension > 0 && bytes.nonEmpty && bytes.length % (4L * dimension) == 0,
      "Invalid centroid matrix")
    val values = new Array[Float](bytes.length / 4)
    ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(values)
    session.sparkContext.broadcast(values)
  }

  private def pack(rows: Seq[Feature], dimension: Int): Array[Float] = {
    val values = new Array[Float](Math.multiplyExact(rows.size, dimension))
    var offset = 0
    rows.foreach { row =>
      require(row._features.size == dimension, "Inconsistent FAISS feature dimension")
      row._features.copyToArray(values, offset)
      offset += dimension
    }
    values
  }

  private def closeWhenExhausted[A](rows: Iterator[A], index: FlatIndex): Iterator[A] =
    new Iterator[A] {
      override def hasNext: Boolean = {
        val remaining = rows.hasNext
        if (!remaining) index.close()
        remaining
      }

      override def next(): A = rows.next()
    }

  private def route(
      rows: Iterator[Feature],
      centroids: Broadcast[Array[Float]],
      dimension: Int,
      k: Int,
      batchSize: Int,
      threads: Int
  ): Iterator[(Feature, Seq[Long])] = {
    if (!rows.hasNext) return Iterator.empty
    val values = centroids.value
    val index = new FlatIndex(dimension, threads)
    index.add(values, values.length / dimension)
    val routed = rows.grouped(batchSize).flatMap { batch =>
      val size = Math.multiplyExact(batch.size, k)
      val labels = new Array[Long](size)
      index.search(pack(batch, dimension), batch.size, k, new Array[Float](size), labels)
      batch.iterator.zip(labels.grouped(k).map(_.toSeq))
    }
    closeWhenExhausted(routed, index)
  }

  def routeDonors(
      data: DataFrame, centroids: Broadcast[Array[Float]], dimension: Int,
      batchSize: Int, threads: Int
  ): DataFrame = {
    val session = data.sparkSession
    import session.implicits._
    data.select("index", "_features").as[Feature].mapPartitions { rows =>
      route(rows, centroids, dimension, 1, batchSize, threads).map {
        case (row, labels) => Donor(row.index, row._features, labels.head)
      }
    }.toDF()
  }

  def routeQueries(
      data: DataFrame, centroids: Broadcast[Array[Float]], dimension: Int,
      probes: Int, batchSize: Int, threads: Int
  ): DataFrame = {
    val session = data.sparkSession
    import session.implicits._
    data.select("index", "_features").as[Feature].mapPartitions { rows =>
      route(rows, centroids, dimension, probes, batchSize, threads).map {
        case (row, labels) => Query(row.index, row._features, labels)
      }
    }.toDF()
  }

  /**
   * Search one donor/query bucket pair. Donors are added in batches, and the
   * entire query bucket is submitted to FAISS in one call. The result iterator
   * reads only JVM arrays, so the native index can close before it is consumed.
   */
  private def searchBucket(
      donors: Iterator[BucketFeature], queries: Iterator[BucketFeature],
      k: Int, donorBatchSize: Int, threads: Int
  ): Iterator[Neighbor] = {
    if (!donors.hasNext || !queries.hasNext) return Iterator.empty
    val donorRows = donors.buffered
    val dimension = donorRows.head._features.size
    val index = new FlatIndex(dimension, threads)
    try {
      val ids = Array.newBuilder[Long]
      donorRows.map(_.feature).grouped(donorBatchSize).foreach { batch =>
        index.add(pack(batch, dimension), batch.size)
        batch.foreach(row => ids += row.index)
      }
      val donorIds = ids.result()
      val neighbors = math.min(k, donorIds.length)
      val queryRows = queries.map(_.feature).toVector
      val queryIds = queryRows.iterator.map(_.index).toArray
      val size = Math.multiplyExact(queryIds.length, neighbors)
      val labels = new Array[Long](size)
      val distances = new Array[Float](size)
      index.search(pack(queryRows, dimension), queryIds.length, neighbors, distances, labels)
      queryIds.iterator.zipWithIndex.flatMap { case (queryId, queryOffset) =>
        val start = queryOffset * neighbors
        (start until start + neighbors).iterator
          .filter(i => labels(i) >= 0)
          .map(i => Neighbor(queryId, distances(i), donorIds(labels(i).toInt)))
      }
    } finally {
      index.close()
    }
  }

  /**
   * Run one search per common cluster and bucket key. The batch size controls
   * donor index construction. Each result is a candidate for the final top-k
   * across donor buckets and probed clusters.
   */
  def searchPairs(
      control: DataFrame, test: DataFrame, k: Int, batchSize: Int, threads: Int
  ): DataFrame = {
    require(k > 0 && batchSize > 0, "FAISS search requires positive k and batch size")
    val session = control.sparkSession
    import session.implicits._

    def buckets(data: DataFrame) = data.select(
      col("_cluster").cast("long").as("_cluster"), col("c_buckets").cast("long").as("c_buckets"),
      col("t_buckets").cast("long").as("t_buckets"), col("index"), col("_features")
    ).as[BucketFeature].groupByKey(_.bucket)

    buckets(control).cogroup(buckets(test)) { (_, donors, queries) =>
      searchBucket(donors, queries, k, batchSize, threads)
    }.toDF()
  }
}
