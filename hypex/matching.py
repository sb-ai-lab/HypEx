from __future__ import annotations

from typing import Literal, cast

from .analyzers.matching import MatchingAnalyzer
from .comparators import Chi2Test, KSTest, TTest
from .comparators.distances import MahalanobisDistance
from .dataset import (
    AdditionalMatchingRole,
    Dataset,
    ExperimentData,
    FeatureRole,
    IndexRole,
    TargetRole,
    TreatmentRole,
)
from .encoders.encoders import DummyEncoder
from .executor import Executor
from .experiments import GroupExperiment
from .experiments.base import Experiment, OnRoleExperiment
from .ml.faiss import FaissNearestNeighbors
from .operators.operators import Bias, MatchingMetrics
from .reporters.matching import MatchingAnalysisTableReporter
from .transformers import TypeCaster
from .ui.base import ExperimentShell
from .ui.matching import MatchingOutput
from .utils.adapter import Adapter
from .utils.index_utils import FaissIndexStorage


class Matching(ExperimentShell):
    """A class for performing matching analysis with configurable distance metrics and quality tests.

    This class provides functionality to identify groups that are similar to each other
    using various distance metrics and quality assessment methods.

    Matching interprets one unique, non-null ``IndexRole`` column as a business
    identifier. Extracted ``indexes`` then contain these identifiers for source and
    matched rows, with missing values for unmatched rows. Extracted ``full_data`` is
    indexed by the same identifier. Other experiment types do not interpret this role.

    Args:
        group_match (bool, optional): Whether to perform matching independently
            within levels of a column marked by ``GroupingRole``. Required when
            ``group_match=True``. Defaults to False.
        distance (Literal["mahalanobis", "l2"], optional): Distance metric to use for matching.
            Options are "mahalanobis" or "l2". Defaults to "mahalanobis".
        metric (Literal["atc", "att", "ate"], optional): Type of treatment effect to estimate.
            "atc" = average treatment effect on controls
            "att" = average treatment effect on treated
            "ate" = average treatment effect
            Defaults to "ate".
        bias_estimation (bool, optional): Whether to estimate bias. Defaults to True.
        quality_tests (Union[str, List[str]], optional): Quality tests to perform.
            Options are "chi2-test", "ks-test", "t-test", or "auto".
            Can be a single test or list of tests. Defaults to "auto".
        faiss_mode (Literal["base", "fast", "auto"], optional): Faiss mode to use for matching.
            Options are "base", "fast", or "auto". Defaults to "auto".
        n_neighbors (int, optional): Number of neighbors to use for matching. Defaults to 1.

    Examples
    --------
    .. code-block:: python

        # Basic matching with default settings
        matching = Matching()
        results = matching.execute(data)

        # Matching with L2 distance and specific quality tests
        matching = Matching(
            distance="l2",
            quality_tests=["t-test", "ks-test"]
        )
        results = matching.execute(data)

        # Group matching with ATT estimation
        matching = Matching(
            group_match=True,
            metric="att",
            bias_estimation=True
        )
        results = matching.execute(data)
    """

    @staticmethod
    def _make_experiment(
        group_match: bool = False,
        distance: Literal["mahalanobis", "l2"] = "mahalanobis",
        metric: Literal["atc", "att", "ate"] = "ate",
        bias_estimation: bool = True,
        quality_tests: (
            Literal["ks-test", "t-test", "chi2-test", "auto"]
            | list[Literal["ks-test", "t-test", "chi2-test", "auto"]]
        ) = "auto",
        faiss_mode: Literal["base", "fast", "auto"] = "auto",
        n_neighbors: int = 1,
        weights: dict[str, float] | None = None,
        encode_categories: bool = True,
    ) -> Experiment:
        """Creates an experiment configuration with specified matching parameters.

        Args:
            group_match (bool, optional): Whether to perform matching independently
            within levels of a column marked by ``GroupingRole``. Required when
            ``group_match=True``. Defaults to False.
        distance (Literal["mahalanobis", "l2"], optional): Distance metric to use for matching.
            Options are "mahalanobis" or "l2". Defaults to "mahalanobis".
        metric (Literal["atc", "att", "ate"], optional): Type of treatment effect to estimate.
            "atc" = average treatment effect on controls
            "att" = average treatment effect on treated
            "ate" = average treatment effect
            Defaults to "ate".
        bias_estimation (bool, optional): Whether to estimate bias. Defaults to True.
        quality_tests (Union[str, List[str]], optional): Quality tests to perform.
            Options are "ks-test", "t-test", "chi2-test" or "auto".
            Can be a single test or list of tests. Defaults to "auto", which performs all tests.
        faiss_mode (Literal["base", "fast", "auto"], optional): Faiss mode to use for matching.
            Options are "base", "fast", or "auto". Defaults to "auto".
        n_neighbors (int, optional): Number of neighbors to use for matching. Defaults to 1.

        Returns:
            Experiment: Configured experiment object with specified matching parameters.

        Examples
        --------
        .. code-block:: python

            exp = Matching._make_experiment(
                distance="l2",
                metric="att",
                quality_tests=["t-test"]
            )
        """
        distance_mapping = {
            "mahalanobis": MahalanobisDistance(
                grouping_role=TreatmentRole(), weights=weights
            ),
            # "l2": L2Distance(grouping_role=TreatmentRole(), weights=weights),
        }
        test_mapping = {
            "t-test": TTest(
                compare_by="matched_pairs",
                grouping_role=TreatmentRole(),
                baseline_role=AdditionalMatchingRole(),
            ),
            # "psi": PSI(grouping_role=TreatmentRole(), compare_by="groups"),
            "ks-test": KSTest(
                grouping_role=TreatmentRole(),
                compare_by="matched_pairs",
                baseline_role=AdditionalMatchingRole(),
            ),
            "chi2-test": Chi2Test(
                grouping_role=TreatmentRole(),
                compare_by="matched_pairs",
                baseline_role=AdditionalMatchingRole(),
            ),
        }
        two_sides = metric == "ate"
        test_pairs = metric == "atc"
        executors: list[Executor] = [
            FaissNearestNeighbors(
                grouping_role=TreatmentRole(),
                two_sides=two_sides,
                test_pairs=test_pairs,
                faiss_mode=faiss_mode,
                n_neighbors=n_neighbors,
            ),
        ]
        if bias_estimation:
            executors += [
                Bias(grouping_role=TreatmentRole(), target_roles=[TargetRole()]),
            ]
        executors += [
            MatchingMetrics(
                grouping_role=TreatmentRole(),
                target_roles=[TargetRole()],
                metric=metric,
                n_neighbors=n_neighbors,
            ),
            MatchingAnalyzer(),
        ]
        if quality_tests == "auto":
            executors += [
                OnRoleExperiment(
                    executors=list(test_mapping.values()),
                    role=FeatureRole(),
                )
            ]
        else:
            selected_tests = Adapter.to_list(quality_tests)
            executors += [
                OnRoleExperiment(
                    executors=[test_mapping[test] for test in selected_tests],
                    role=FeatureRole(),
                )
            ]
        executors = (
            executors if distance == "l2" else [distance_mapping[distance], *executors]
        )
        dtype: dict[type, type] = {int: float}
        executors = [
            TypeCaster(
                dtype=dtype,
                roles=[FeatureRole(), TargetRole()],
            ),
            *executors,
        ]
        executors = executors if not encode_categories else [DummyEncoder(), *executors]
        return (
            Experiment(executors=executors)
            if not group_match
            else GroupExperiment(
                executors=executors,
                reporter=MatchingAnalysisTableReporter(),
            )
        )

    def __init__(
        self,
        group_match: bool = False,
        distance: Literal["mahalanobis", "l2"] = "mahalanobis",
        # metric: Literal["atc", "att", "ate"] = "ate",
        bias_estimation: bool = True,
        quality_tests: (
            Literal["ks-test", "t-test", "chi2-test", "auto"]
            | list[Literal["ks-test", "t-test", "chi2-test", "auto"]]
        ) = "auto",
        faiss_mode: Literal["base", "fast", "auto"] = "auto",
        n_neighbors: int = 1,
        weights: dict[str, float] | None = None,
        encode_categories: bool = True,
        extract_full_data: bool = False,
        compute_indexes: bool = False,
    ):
        metric: Literal["atc", "att", "ate"] = "ate"
        super().__init__(
            experiment=self._make_experiment(
                group_match,
                distance,
                metric,
                bias_estimation,
                quality_tests,
                faiss_mode,
                n_neighbors,
                weights,
                encode_categories,
            ),
            output=MatchingOutput(
                GroupExperiment if group_match else MatchingAnalyzer,
                extract_full_data=extract_full_data,
                compute_indexes=compute_indexes,
            ),
        )

    @staticmethod
    def _prepare_index_role(
        data: Dataset | ExperimentData,
    ) -> Dataset | ExperimentData:
        ds = data.ds if isinstance(data, ExperimentData) else data
        index_fields = ds.search_columns(IndexRole())
        if not index_fields:
            return data
        if len(index_fields) > 1:
            raise ValueError("Matching supports exactly one IndexRole column.")

        index_field = index_fields[0]
        index_data = ds[index_field]
        if index_data.count_nulls()[index_field]:
            raise ValueError(f"IndexRole column '{index_field}' contains null values.")
        if index_data.nunique(dropna=False)[index_field] != len(ds):
            raise ValueError(
                f"IndexRole column '{index_field}' must contain unique values."
            )

        prepared_ds = ds.reset_index(drop=True)
        if isinstance(data, ExperimentData):
            return data.copy(data=prepared_ds)
        return cast(Dataset, prepared_ds)

    def execute(self, data: Dataset | ExperimentData):
        try:
            return super().execute(self._prepare_index_role(data))
        finally:
            FaissIndexStorage.cleanup()
