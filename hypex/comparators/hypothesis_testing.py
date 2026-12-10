from __future__ import annotations

from typing import cast

from ..dataset import Dataset, SmallDataset
from ..dataset.backends import PandasDataset
from ..extensions.scipy_stats import (
    GroupChi2TestExtension,
    GroupKSTestExtension,
    GroupTTestExtension,
    GroupUTestExtension,
)
from ..utils.constants import NUMBER_TYPES_LIST
from ..utils.registry import backend_factory
from .abstract import GroupHypothesisTesting
from .comparators import Chi2Test, KSTest, TTest, UTest


@backend_factory.register(TTest, PandasDataset)
class GroupTTest(GroupHypothesisTesting):
    @property
    def search_types(self) -> list[type] | None:
        return NUMBER_TYPES_LIST

    @classmethod
    def _inner_function(
        cls, data: Dataset, test_data: Dataset | None = None, **kwargs
    ) -> SmallDataset | float:
        reliability = kwargs.pop("reliability", 0.05)
        return GroupTTestExtension(reliability).calc(data, other=test_data, **kwargs)


@backend_factory.register(KSTest, PandasDataset)
class GroupKSTest(GroupHypothesisTesting):
    @property
    def search_types(self) -> list[type] | None:
        return NUMBER_TYPES_LIST

    @classmethod
    def _inner_function(
        cls, data: Dataset, test_data: Dataset | None = None, **kwargs
    ) -> SmallDataset | float:
        test_cls = cast(
            "type[GroupKSTestExtension]",
            backend_factory.resolve_backend(GroupKSTestExtension, data),
        )
        reliability = kwargs.pop("reliability", 0.05)
        return test_cls(reliability).calc(data, other=test_data, **kwargs)


@backend_factory.register(UTest, PandasDataset)
class GroupUTest(GroupHypothesisTesting):
    """Mann-Whitney U test for Pandas backend.

    Uses ``scipy.stats.mannwhitneyu`` on raw arrays collected to the
    driver.  For the Spark backend, ``StatsUTest`` (registered via
    ``@backend_factory.register(UTest, SparkDataset)`` in
    ``stats_hypothesis_testing.py``) is used instead — it computes
    the U statistic from pre-aggregated histograms without collecting
    raw data.
    """

    @property
    def search_types(self) -> list[type] | None:
        return NUMBER_TYPES_LIST

    @classmethod
    def _inner_function(
        cls, data: Dataset, test_data: Dataset | None = None, **kwargs
    ) -> SmallDataset | float:
        reliability = kwargs.pop("reliability", 0.05)
        return GroupUTestExtension(reliability).calc(data, other=test_data, **kwargs)


@backend_factory.register(Chi2Test, PandasDataset)
class GroupChi2Test(GroupHypothesisTesting):
    @property
    def search_types(self) -> list[type] | None:
        return [str]

    @classmethod
    def _inner_function(
        cls, data: Dataset, test_data: Dataset | None = None, **kwargs
    ) -> SmallDataset | float:
        test_cls = cast(
            "type[GroupChi2TestExtension]",
            backend_factory.resolve_backend(GroupChi2TestExtension, data),
        )
        reliability = kwargs.pop("reliability", 0.05)
        return test_cls(reliability=reliability).calc(data, other=test_data, **kwargs)
