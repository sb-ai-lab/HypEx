"""Choose per-centroid bucket counts from routed counts and task budgets.

These functions run on the driver using already collected statistics. The
memory and work limits use nominal bucket sizes under uniform hashing.
"""

from __future__ import annotations

from dataclasses import dataclass

# JVM array lengths use signed ints. Keep the usual soft limit below their maximum.
_MAX_ARRAY_LENGTH = 2**31 - 9


def _ceil_div(count: int, size: int) -> int:
    """Return the groups of positive capacity `size` needed for `count` rows."""
    return (count + size - 1) // size


@dataclass(frozen=True)
class BucketMemory:
    """Estimate the build and search peaks for one pair in a Scala task.

    `heap_bytes`, `native_bytes`, and optional `total_bytes` are per-task
    budgets after reserving memory for other uses. `dimensions` is the number
    of float32 features and `neighbors` is the requested top-k. During index
    construction only `donor_batch_size` input rows are packed at a time.
    `row_overhead_bytes` estimates the representation overhead per row,
    and `index_capacity_factor` accounts for extra space in the flat index.
    """

    heap_bytes: int
    native_bytes: int
    dimensions: int
    neighbors: int
    donor_batch_size: int
    row_overhead_bytes: int
    index_capacity_factor: int
    total_bytes: int | None = None

    def __post_init__(self) -> None:
        """Check that the overhead estimates cannot reduce the modeled footprint."""
        if self.row_overhead_bytes < 0 or self.index_capacity_factor < 1:
            raise ValueError("Invalid Scala Matching bucket memory model.")

    def query_limit(self, donors: int) -> int:
        """Return the largest whole query bucket that fits with `donors` rows.

        First check the build peak, including the donor ID builder and the
        current batch being copied into the index. Then reserve the live index
        and IDs before dividing the remaining budgets by the per-query cost.
        The JVM holds the query rows, packed vectors, IDs, labels and distances.
        The native estimate allows for float array copies and two label buffers.
        Array length limits apply in addition to the byte budgets. Zero means
        the modeled task cannot search even one query for that donor bucket.
        """
        vector_bytes = 4 * self.dimensions
        row_bytes = vector_bytes + self.row_overhead_bytes
        donor_id_bytes = 8 * donors
        index_bytes = self.index_capacity_factor * vector_bytes * donors
        batch = min(donors, self.donor_batch_size)
        build_heap = 2 * donor_id_bytes + batch * (row_bytes + vector_bytes)
        build_native = index_bytes + batch * vector_bytes
        if (
            max(donors, batch * self.dimensions) > _MAX_ARRAY_LENGTH
            or build_heap > self.heap_bytes
            or build_native > self.native_bytes
            or (
                self.total_bytes is not None
                and build_heap + build_native > self.total_bytes
            )
        ):
            return 0

        neighbors = min(self.neighbors, donors)
        query_heap_bytes = row_bytes + vector_bytes + 8 + 12 * neighbors
        query_native_bytes = vector_bytes + 20 * neighbors
        limit = min(
            (self.heap_bytes - donor_id_bytes) // query_heap_bytes,
            (self.native_bytes - index_bytes) // query_native_bytes,
            _MAX_ARRAY_LENGTH // self.dimensions,
            _MAX_ARRAY_LENGTH // neighbors,
        )
        if self.total_bytes is not None:
            limit = min(
                limit,
                (self.total_bytes - donor_id_bytes - index_bytes)
                // (query_heap_bytes + query_native_bytes),
            )
        return max(0, limit)


def choose_buckets(
    donors: int, queries: int, work_limit: int, memory: BucketMemory
) -> tuple[int, int]:
    """Choose `(donor_buckets, query_buckets)` for one routed centroid.

    `work_limit` is the maximum number of comparisons in a pair of buckets.
    For each distinct donor bucket size, choose the smallest query bucket
    count that satisfies both `memory` and this limit. The objective is the
    number of shuffled rows, `donors * query_buckets + queries * donor_buckets`.
    At equal shuffle counts prefer fewer donor buckets.

    As donor bucket counts increase, the opposite side costs more to
    replicate. Once a candidate is found, use its shuffle cost to bound the
    query bucket count and jump over donor sizes that cannot improve on it.
    Return `(1, 1)` for an empty side. Raise `ValueError` if a nonempty
    centroid cannot fit even one donor and one query.
    """
    if not donors or not queries:
        return 1, 1

    def donor_limit(max_donors: int, required_queries: int) -> int:
        """Find the largest index that leaves room for `required_queries`."""
        # A smaller donor group cannot increase either modeled peak.
        low, high = 0, max_donors
        while low < high:
            middle = (low + high + 1) // 2
            if memory.query_limit(middle) >= required_queries:
                low = middle
            else:
                high = middle - 1
        return low

    donor_rows = donors
    if donors > work_limit or memory.query_limit(donors) == 0:
        donor_rows = donor_limit(min(donors, work_limit), 1)
        if donor_rows == 0:
            raise ValueError("The Scala Matching memory budget cannot fit one pair.")

    donor_buckets = _ceil_div(donors, donor_rows)
    best: tuple[int, int, int] | None = None
    # At most one candidate per bucket count up to one bucket per donor.
    for _ in range(donor_buckets, donors + 1):
        donor_rows = _ceil_div(donors, donor_buckets)
        query_limit = min(memory.query_limit(donor_rows), work_limit // donor_rows)
        query_buckets = _ceil_div(queries, query_limit)
        shuffle = donors * query_buckets + queries * donor_buckets
        if best is None or shuffle < best[0]:
            best = shuffle, donor_buckets, query_buckets

        if query_buckets == 1 or donor_rows == 1:
            break

        # For x > 1, ceil(donors / bD) stays at x through floor((donors - 1) / (x - 1)).
        next_donor_buckets = (donors - 1) // (donor_rows - 1) + 1
        # Counts are integral. A larger bD must beat the best shuffle by a row.
        max_query_buckets = (best[0] - 1 - queries * next_donor_buckets) // donors
        if max_query_buckets < 1:
            break

        # The shuffle budget becomes tighter as donor_buckets increases.
        required_queries = _ceil_div(queries, max_query_buckets)
        next_donor_rows = _ceil_div(donors, next_donor_buckets)
        upper_donor_rows = min(next_donor_rows, work_limit // required_queries)
        if (
            upper_donor_rows < next_donor_rows
            or memory.query_limit(next_donor_rows) < required_queries
        ):
            donor_rows = donor_limit(upper_donor_rows, required_queries)
            if donor_rows == 0:
                break
            next_donor_buckets = _ceil_div(donors, donor_rows)
        donor_buckets = next_donor_buckets

    assert best is not None
    return best[1:]


def plan_matching_buckets(
    donors: dict[int, int],
    queries: dict[int, int],
    *,
    memory: BucketMemory,
    parallelism: int,
    work_factor: int,
    work_limit: int | None = None,
) -> dict[int, tuple[int, int]]:
    """Map donor centroid IDs to bucket counts for one direction of search.

    `donors` and `queries` map centroid IDs to routed row counts. A query may
    contribute to several centroids. Unless `work_limit` is supplied, divide
    total comparisons by the estimated concurrent tasks `parallelism`, round
    up, and multiply by `work_factor`. Use this common comparisons-per-pair
    limit and the same per-task `memory` model for each centroid.
    """
    if work_limit is None:
        if work_factor < 1:
            raise ValueError("FAISS_BUCKET_WORK_FACTOR must be a positive integer.")
        total_work = sum(count * queries.get(key, 0) for key, count in donors.items())
        work_limit = max(1, work_factor * _ceil_div(total_work, parallelism))
    elif work_limit < 1:
        raise ValueError("FAISS_BUCKET_WORK_LIMIT must be a positive integer.")

    return {
        key: choose_buckets(count, queries.get(key, 0), work_limit, memory)
        for key, count in donors.items()
    }
