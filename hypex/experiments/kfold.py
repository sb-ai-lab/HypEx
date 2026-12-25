from __future__ import annotations

from ..analyzers import KFoldAnalyzer
from ..executor import Executor
from ..ml.models import MLModel
from ..utils import Adapter
from .base_complex import CycledExperiment


class KFoldExperiment(CycledExperiment):
    def __init__(
        self,
        pre_executors: list[Executor],
        executors: list[Executor],
        models: list[MLModel],
        reporter,
        n_iterations: int,
        transformer = None,
        key = ""
    ):
        super().__init__(pre_executors, executors, reporter, n_iterations, transformer, key)
        self.models = Adapter.to_list(models)
        self.analyzer = KFoldAnalyzer()

        if n_iterations < 2:
            raise ValueError("K-fold should be at least two iterations.")
