"""Static regression checks for the result of groupby operations."""

from typing_extensions import assert_type

from hypex.dataset import Dataset, SmallDataset


def check_groupby(ds: Dataset, small: SmallDataset) -> None:
    group = ds.groupby("g")
    assert_type(group.agg("sum"), Dataset)
    assert_type(group.apply(lambda frame: frame), Dataset)
    assert_type(group.mean(), Dataset)
    assert_type(group.count(), Dataset)
    assert_type(group.min(), Dataset)
    assert_type(group.max(), Dataset)
    assert_type(group.first(), Dataset)
    assert_type(group.last(), Dataset)
    assert_type(group.std(), Dataset)
    assert_type(group.var(), Dataset)
    assert_type(group.median(), Dataset)
    assert_type(group.prod(), Dataset)
    assert_type(group.value_counts(), Dataset)
    assert_type(group.size(), Dataset)
    assert_type(small.groupby("g").sum(), SmallDataset)
