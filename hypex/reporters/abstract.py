from __future__ import annotations

import html
import inspect
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, cast

import numpy as np

from ..comparators import GroupDifference, GroupSizes
from ..dataset import Dataset, ExperimentData, SmallDataset
from ..dataset.roles import InfoRole, StatisticRole, TreatmentRole
from ..utils import ID_SPLIT_SYMBOL, Adapter, ExperimentDataEnum
from ..utils.constants import NAME_BORDER_SYMBOL, TEST_NAME_NORMALIZATION
from ..utils.errors import AbstractMethodError, NotFoundInExperimentDataError

REPORTABLE_METRICS = frozenset(
    {
        "pass",
        "p-value",
        "difference",
        "difference %",
        "control mean",
        "test mean",
        "ci lower",
        "ci upper",
    }
)


@dataclass(frozen=True)
class ResultKey:
    """Dataclass representing a parsed composite identifier.

    Provides a structured and type-safe alternative to manually parsing
    IDs separated by ``ID_SPLIT_SYMBOL``.
    """

    executor: str
    params_hash: str
    field: str

    @classmethod
    def from_id(cls, id_str: str) -> ResultKey:
        """Parse a composite ID string into a ``ResultKey`` instance.

        Args:
            id_str: The raw ID string, typically containing executor name,
                parameter hash, and field name separated by ``ID_SPLIT_SYMBOL``.

        Returns:
            A ``ResultKey`` instance. If the string cannot be split into
            three parts, the entire string is assigned to both ``executor``
            and ``field``.
        """
        parts = id_str.split(ID_SPLIT_SYMBOL)
        if len(parts) == 3:
            return cls(executor=parts[0], params_hash=parts[1], field=parts[2])
        return cls(executor=id_str, params_hash="", field=id_str)


def _normalize_value(val: Any) -> Any:
    """Normalize cell values to basic Python types.

    Converts numpy/pandas scalars, lists, or arrays to native Python
    types. Replaces ``NaN`` floats with ``None`` and unwraps single-element
    collections.

    Args:
        val: The raw value extracted from a dataset.

    Returns:
        The normalized value, or ``None`` if empty/NaN.
    """
    if val is None:
        return None

    if isinstance(val, np.generic):
        val = val.item()

    if isinstance(val, (int, float, str, bool)):
        if isinstance(val, float) and np.isnan(val):
            return None
        return val

    if hasattr(val, "item"):
        try:
            item_val = val.item()
            if isinstance(item_val, float) and np.isnan(item_val):
                return None
            return item_val
        except (ValueError, TypeError, AttributeError):
            pass

    if isinstance(val, (list, tuple, np.ndarray)) and len(val) > 0:
        return _normalize_value(val[0])

    return val


def _get_index_values(table: Dataset | SmallDataset) -> list[Any]:
    """Extract index values from a dataset in a backend-agnostic way.

    Delegates to :meth:`Adapter.to_list` which handles ``pd.Index``
    (``.tolist()``), ``ps.Index`` (``.to_list()``), and plain
    iterables uniformly.

    Args:
        table: The dataset instance.

    Returns:
        A list of index values.
    """
    return Adapter.to_list(table.raw_data.index)


def _normalize_group_name(group: str) -> str:
    """Normalize group names by stripping tuple notation.

    StatsComparator may produce tuple keys like '(1,)' while
    GroupsComparator produces plain strings like '1'.
    This function unifies them so the reporter merges rows correctly.

    Examples:
        '(1,)'   -> '1'
        '(2,)'   -> '2'
        "('a',)" -> "'a'"  (multi-value tuples are left as-is)
        '1'      -> '1'   (already normal)
    """
    stripped = group.strip()
    if stripped.startswith("(") and stripped.endswith(")"):
        inner = stripped[1:-1]
        # Remove trailing comma for single-element tuples: "1," -> "1"
        if inner.endswith(","):
            inner = inner[:-1]
        # Only simplify if there's no remaining comma (single-element tuple)
        if "," not in inner:
            return inner.strip()
    return group


def _extract_from_comparator(
    data: ExperimentData, comparator_id: str, front: bool
) -> dict[str, Any]:
    """Extract and flatten metrics from a comparator's analysis table.

    Args:
        data: The experiment data container.
        comparator_id: The unique ID of the comparator in ``analysis_tables``.
        front: If ``True``, uses spaces as separators in output keys;
            otherwise uses ``ID_SPLIT_SYMBOL``.

    Returns:
        A flat dictionary mapping composite keys to normalized metric values.
    """
    table = data.analysis_tables.get(comparator_id)
    if table is None or table.is_empty():
        return {}
    key = ResultKey.from_id(comparator_id)
    sep = " " if front else ID_SPLIT_SYMBOL
    result = {}
    records = table.to_records()
    index_values = _get_index_values(table)

    for idx_val, row_dict in zip(index_values, records):
        idx_str = str(idx_val)
        if NAME_BORDER_SYMBOL in idx_str:
            group, feature = idx_str.split(NAME_BORDER_SYMBOL, 1)
        else:
            group = idx_str
            feature = key.field
        group = _normalize_group_name(group)

        for col, val in row_dict.items():
            full_key = f"{feature}{sep}{key.executor}{sep}{col}{sep}{group}"
            result[full_key] = _normalize_value(val)
    return result


def extract_tests(
    data: ExperimentData, test_classes: list[type], front: bool
) -> dict[str, Any]:
    """Extract test outcomes (p-values and pass flags) for specified test classes.

    Args:
        data: The experiment data container.
        test_classes: List of comparator classes to search for.
        front: Formatting flag for the output dictionary keys.

    Returns:
        A dictionary containing only ``'pass'`` and ``'p-value'`` entries
        for the requested tests.
    """
    result = {}
    for cls_ in test_classes:
        ids = data.get_ids(cls_, searched_space=ExperimentDataEnum.analysis_tables)
        for id_list in ids.get(cls_.__name__, {}).values():
            for cid in id_list:
                for k, v in _extract_from_comparator(data, cid, front).items():
                    if "pass" in k or "p-value" in k:
                        result[k] = v
    return result


def extract_group_difference(data: ExperimentData, front: bool) -> dict[str, Any]:
    """Extract group difference metrics (e.g., means, differences).

    Args:
        data: The experiment data container.
        front: Formatting flag for the output dictionary keys.

    Returns:
        A dictionary of group difference results.
    """
    ids = data.get_ids(GroupDifference)[GroupDifference.__name__][
        ExperimentDataEnum.analysis_tables.value
    ]
    ids = [cid for cid in ids if not cid.endswith(f"{NAME_BORDER_SYMBOL}stats")]
    out = {}
    for cid in ids:
        out.update(_extract_from_comparator(data, cid, front))
    return out


def extract_group_sizes(data: ExperimentData, front: bool) -> dict[str, Any]:
    """Extract group size information.

    Args:
        data: The experiment data container.
        front: Formatting flag for the output dictionary keys.

    Returns:
        A dictionary containing group sizes and their percentages.
    """
    ids = data.get_ids(GroupSizes)[GroupSizes.__name__][
        ExperimentDataEnum.analysis_tables.value
    ]
    ids = [cid for cid in ids if not cid.endswith(f"{NAME_BORDER_SYMBOL}stats")]
    if not ids:
        raise NotFoundInExperimentDataError(GroupSizes.__name__)
    return _extract_from_comparator(data, ids[0], front)


def extract_analyzer_data(
    data: ExperimentData, analyzer_class: type | str
) -> dict[str, Any]:
    """Extract aggregated metrics from a specific analyzer.

    Args:
        data: The experiment data container.
        analyzer_class: The class or name of the analyzer to retrieve data from.

    Returns:
        A flat dictionary of the first row of the analyzer's results.
    """
    cid = data.get_one_id(analyzer_class, ExperimentDataEnum.analysis_tables)
    table = data.analysis_tables[cid]
    if table.is_empty():
        return {}

    records = table.to_records()
    if not records:
        return {}

    row_dict = records[0]
    return {col: _normalize_value(val) for col, val in row_dict.items()}


class Reporter(ABC):
    """Abstract base class for all experiment reporters.

    Provides parameter introspection via :meth:`get_params` and
    rich string / HTML representations for Jupyter notebooks.
    """

    #: Maximum number of list/dict elements rendered before truncation.
    _HTML_MAX_ITEMS: ClassVar[int] = 10

    #: Inline CSS for nested HTML tables.
    _HTML_TABLE: ClassVar[str] = (
        "border-collapse:collapse; margin:2px 0 2px 10px; "
        "font-family:monospace; font-size:12px;"
    )

    #: Inline CSS for every HTML table cell.
    _HTML_CELL: ClassVar[str] = (
        "border:1px solid #d0d0d0; padding:2px 8px; "
        "text-align:left; vertical-align:top;"
    )

    # ── Parameter introspection ──────────────────────────────────────

    def get_params(self, deep: bool = False) -> dict[str, Any]:
        """Return the initialization parameters of this reporter.

        Mirrors the ``scikit-learn`` / :class:`~hypex.executor.Executor`
        ``get_params`` API: the ``__init__`` signature of the concrete
        class is inspected and the current value of every named argument
        is read from the instance attribute with the same name.

        Args:
            deep: If ``True``, parameters of nested objects that
                implement ``get_params`` are collected recursively
                and stored under ``<name>┆<nested_name>`` keys.
                Defaults to ``False``.

        Returns:
            A mapping ``{parameter_name: current_value}`` for every
            named ``__init__`` argument.  ``*args`` / ``**kwargs``
            are skipped.
        """
        init_params = inspect.signature(type(self).__init__).parameters
        out: dict[str, Any] = {}
        for name, param in init_params.items():
            if name == "self":
                continue
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            value = getattr(self, name, param.default)
            if deep and hasattr(value, "get_params") and not isinstance(value, type):
                deep_items = value.get_params().items()
                out.update(
                    (name + NAME_BORDER_SYMBOL + k, val) for k, val in deep_items
                )
            out[name] = value
        return out

    def _repr_params(self) -> dict[str, Any]:
        """Collect the parameters shown by ``__repr__`` and ``_repr_html_``.

        Subclasses may override this to append class-level configuration
        (e.g. the ``tests`` ClassVar) that is not captured by
        ``get_params``.

        Returns:
            A mapping ``{parameter_name: value}`` ready to be rendered.
        """
        params = self.get_params(deep=False)
        # Append the ``tests`` class variable when present — it is the
        # primary configuration for test-extracting reporters.
        tests = getattr(self, "tests", None)
        if tests and "tests" not in params:
            params = {**params, "tests": tests}
        return params

    # ── HTML rendering helpers ───────────────────────────────────────

    @classmethod
    def _html_value(cls, value: Any) -> str:
        """Render a single parameter value as an HTML snippet.

        Rendering rules (applied recursively):

        * :class:`Reporter` — a collapsible ``<details>`` block whose
          content is the reporter's own parameter table.
        * ``type`` — rendered via ``__name__`` inside ``<code>``.
        * ``range`` — a compact ``repr``.
        * ``list`` / ``tuple`` — a sub-table with one row per element,
          truncated after :attr:`_HTML_MAX_ITEMS` rows.
        * ``Mapping`` — a sub-table with one row per key.
        * Any other value — an escaped ``repr`` inside ``<pre>``.

        Args:
            value: The parameter value to render.

        Returns:
            An HTML string safe for embedding into a table cell.
        """
        if isinstance(value, Reporter):
            return (
                f"<details><summary style='cursor:pointer; font-family:monospace;'>"
                f"<b>{html.escape(type(value).__name__)}</b></summary>"
                f"{value._repr_html_()}</details>"
            )
        if isinstance(value, type):
            return f"<code>{html.escape(value.__name__)}</code>"
        if isinstance(value, range):
            return f"<pre style='margin:0;'>{html.escape(repr(value))}</pre>"
        if isinstance(value, (list, tuple)):
            items = list(value)
            truncated = len(items) > cls._HTML_MAX_ITEMS
            shown = items[: cls._HTML_MAX_ITEMS] if truncated else items
            body = "".join(
                f"<tr>"
                f"<td style='{cls._HTML_CELL}; color:#999;'>[{i}]</td>"
                f"<td style='{cls._HTML_CELL}'>{cls._html_value(item)}</td>"
                f"</tr>"
                for i, item in enumerate(shown)
            )
            if truncated:
                body += (
                    f"<tr><td colspan='2' style='{cls._HTML_CELL}; color:#999;'>"
                    f"… and also {len(items) - cls._HTML_MAX_ITEMS}</td></tr>"
                )
            return f"<table style='{cls._HTML_TABLE}'>{body}</table>"
        if isinstance(value, Mapping):
            body = "".join(
                f"<tr>"
                f"<td style='{cls._HTML_CELL}'><code>"
                f"{html.escape(getattr(k, '__name__', None) or repr(k))}</code></td>"
                f"<td style='{cls._HTML_CELL}'>{cls._html_value(v)}</td>"
                f"</tr>"
                for k, v in value.items()
            )
            return f"<table style='{cls._HTML_TABLE}'>{body}</table>"
        return f"<pre style='margin:0;'>{html.escape(repr(value))}</pre>"

    # ── String / HTML representations ────────────────────────────────

    def __repr__(self) -> str:
        """Return a concise string representation of the reporter.

        Example::

            AATestReporter(output_format='dict', front=False)
            DatasetReporter(dict_reporter=DictReporter(front=True),
                            output_format='dataset', single_row=False)
        """
        class_name = self.__class__.__name__
        params = self._repr_params()
        if not params:
            return f"{class_name}()"
        params_str = ", ".join(f"{k}={v!r}" for k, v in params.items())
        return f"{class_name}({params_str})"

    def _repr_html_(self) -> str:
        """Return an HTML representation for Jupyter / IPython display.

        Renders a parameter table identical in style to
        :meth:`Executor._repr_html_`.
        """
        rows = "".join(
            f"<tr>"
            f"<td style='{self._HTML_CELL}'><code>{html.escape(str(name))}</code></td>"
            f"<td style='{self._HTML_CELL}'>{self._html_value(value)}</td>"
            f"</tr>"
            for name, value in self._repr_params().items()
        )
        header = (
            f"<tr><th style='{self._HTML_CELL}'>Parameter</th>"
            f"<th style='{self._HTML_CELL}'>Value</th></tr>"
        )
        return (
            f"<div style='font-family:monospace; display:inline-block;'>"
            f"<b>{html.escape(type(self).__name__)}</b>"
            f"<table style='{self._HTML_TABLE}'>{header}{rows}</table>"
            f"</div>"
        )

    # ── Abstract interface ───────────────────────────────────────────

    @abstractmethod
    def report(self, data: ExperimentData) -> Any:
        """Generate a report from the experiment data.

        Args:
            data: The experiment data container.

        Returns:
            The formatted report content.

        Raises:
            AbstractMethodError: If not implemented by subclass.
        """
        raise AbstractMethodError


class DictReporter(Reporter, ABC):
    """Base reporter that outputs results as a flat dictionary."""

    def __init__(self, front: bool = True):
        """Initialize the dictionary reporter.

        Args:
            front: If ``True``, formats keys for front-end display (e.g.,
                using spaces instead of symbols). Defaults to ``True``.
        """
        self.front = front

    def _report(self, data: ExperimentData) -> dict[str, Any]:
        """Internal method to build the dictionary report.

        Subclasses should override this to implement specific extraction logic.

        Args:
            data: The experiment data container.

        Returns:
            An empty dictionary by default.
        """
        return {}

    def report(self, data: ExperimentData) -> dict[str, Any]:
        """Generate the final dictionary report.

        Args:
            data: The experiment data container.

        Returns:
            The formatted dictionary.
        """
        return self._report(data)


class TestDictReporter(DictReporter, ABC):
    """Reporter specialized for statistical tests with dict-to-dataset conversion."""

    tests: list[type] = []  # noqa: RUF012

    @staticmethod
    def _get_struct_dict(data: dict) -> dict:
        """Convert a flat dictionary into a nested hierarchical structure.

        Parses keys containing ``ID_SPLIT_SYMBOL`` to group metrics by
        field, index, executor, and metric type.

        Args:
            data: The flat dictionary with composite keys.

        Returns:
            A nested dictionary structured as
            ``{field: {index: {executor: {metric: value}}}}``.
        """
        tree: dict[str, Any] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(dict))
        )
        for key, value in data.items():
            if ID_SPLIT_SYMBOL not in key:
                continue
            parts = key.split(ID_SPLIT_SYMBOL)
            if len(parts) >= 4 and parts[2] in REPORTABLE_METRICS:
                tree[parts[0]][parts[3]][parts[1]][parts[2]] = value
        return dict(tree)

    @staticmethod
    def _convert_struct_dict_to_dataset(
        data: dict,
        *,
        invert_pass: bool = False,
    ) -> SmallDataset:
        """Transform a nested dictionary into a ``SmallDataset``.

        Flattens the hierarchical structure into rows, mapping metrics to
        appropriate columns and converting boolean pass flags to strings
        (``'OK'`` / ``'NOT OK'``).

        Args:
            data: The nested dictionary from ``_get_struct_dict``.

        Returns:
            A ``SmallDataset`` containing the structured test results.
        """

        def _is_truthy(v) -> bool:
            """Return True iff v represents a truthy pass value.

            Handles the case where transpose().to_records() stringifies
            booleans (e.g. numpy.bool_(False) → "False"), so a plain
            bool() check would incorrectly treat the non-empty string
            "False" as True.
            """
            if v is None:
                return False
            if isinstance(v, str):
                return v.lower() == "true"
            return bool(v)

        result = []
        for feature, groups in data.items():
            for group, tests in groups.items():
                row = {"feature": feature, "group": group}

                if "GroupDifference" in tests:
                    metrics = tests["GroupDifference"]
                    for k in (
                        "control mean",
                        "test mean",
                        "difference",
                        "difference %",
                        "ci lower",
                        "ci upper",
                    ):
                        if k in metrics:
                            row[k] = metrics.get(k)

                for test_name, metrics in tests.items():
                    if test_name == "GroupDifference":
                        continue
                    norm_name = TEST_NAME_NORMALIZATION.get(test_name, test_name)
                    row[f"{norm_name} pass"] = metrics.get("pass")
                    row[f"{norm_name} p-value"] = metrics.get("p-value")

                result.append(row)

        for row in result:
            for k, v in list(row.items()):
                if "pass" in k:
                    truthy = _is_truthy(v)
                    if invert_pass:
                        # AB convention: significant effect = OK
                        row[k] = "OK" if truthy else "NOT OK"
                    else:
                        # AA Convention: detected difference = NOT OK
                        row[k] = "NOT OK" if truthy else "OK"

        if not result:
            return SmallDataset.from_dict(
                {"feature": [], "group": []},
                roles={"feature": InfoRole(), "group": TreatmentRole()},
            )
        return SmallDataset.from_dict(
            result,
            roles={"feature": InfoRole(), "group": TreatmentRole()},
        )

    def extract_tests(self, data: ExperimentData) -> dict[str, Any]:
        """Extract test results using the reporter's configured test classes and format.

        Args:
            data: The experiment data container.

        Returns:
            A dictionary of test results formatted according to the ``front`` flag.
        """
        return extract_tests(data, self.tests, self.front)


class DatasetReporter(Reporter):
    """Reporter that outputs a ``Dataset``, ``SmallDataset``, or dictionary."""

    def __init__(
        self,
        dict_reporter: DictReporter | DatasetReporter | None = None,
        output_format: Literal["dict", "dataset"] = "dataset",
        single_row: bool = False,
        invert_pass: bool = False,
    ):
        self.dict_reporter = dict_reporter or DictReporter()
        self.output_format = output_format
        self.single_row = single_row
        self.invert_pass = invert_pass

    @property
    def front(self) -> bool:
        return self.dict_reporter.front

    @front.setter
    def front(self, value: bool) -> None:
        self.dict_reporter.front = value

    def _with_front(self, data, front_flag, func):
        old_front = self.dict_reporter.front
        self.dict_reporter.front = front_flag
        try:
            return func(data)
        finally:
            self.dict_reporter.front = old_front

    def _report(self, data: ExperimentData) -> dict[str, Any]:
        return cast("dict[str, Any]", self.dict_reporter.report(data))

    def report(self, data: ExperimentData) -> dict | Dataset | SmallDataset:
        old_front = self.dict_reporter.front
        self.dict_reporter.front = False
        try:
            dict_result = self._report(data)
        finally:
            self.dict_reporter.front = old_front
        if self.output_format == "dict":
            return dict_result
        if self.single_row:
            return self._to_single_row_dataset(dict_result)
        struct_dict = TestDictReporter._get_struct_dict(dict_result)
        return TestDictReporter._convert_struct_dict_to_dataset(
            struct_dict,
            invert_pass=self.invert_pass,
        )

    @staticmethod
    def _to_single_row_dataset(data: dict) -> SmallDataset:
        """Convert flat dict with composite keys to a single-row dataset.

        Each key like ``feature┆Executor┆metric┆group`` becomes a column
        ``feature Executor metric group`` (with normalised test names).
        """
        row: dict[str, Any] = {}
        for key, value in data.items():
            col = str(key)
            if ID_SPLIT_SYMBOL in col:
                col = col.replace(ID_SPLIT_SYMBOL, " ")
            # Normalize executor names: StatsTTest → TTest, etc.
            for raw_name, norm_name in TEST_NAME_NORMALIZATION.items():
                if raw_name != norm_name:
                    col = col.replace(raw_name, norm_name)
            row[col] = _normalize_value(value)
        if not row:
            return SmallDataset.create_empty()
        return SmallDataset.from_dict([row], roles={c: StatisticRole() for c in row})

    @staticmethod
    def convert_to_dataset(data: dict) -> Dataset | SmallDataset:
        struct_dict = TestDictReporter._get_struct_dict(data)
        return TestDictReporter._convert_struct_dict_to_dataset(struct_dict)
