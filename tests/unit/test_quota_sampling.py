from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from hypex.dataset import Dataset, InfoRole
from hypex.splitters import quota_sample
from hypex.utils import BackendsEnum
from hypex.utils.tutorial_data_creation import create_test_data


def streams():
    reference = pd.DataFrame({"stratum": list("AAAABBBBCC")})
    pool = pd.DataFrame(
        {
            "id": list("abcdefghijkl"),
            "stratum": list("AABBBBBBDDDD"),
            "cs": [0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1],
        },
        index=pd.Index(range(100, 112), name="source_index"),
    )
    return reference, pool


@pytest.mark.parametrize(
    ("rank", "expected"), [(1, [2, 2, 0, 1]), (2, [2, 6, 0, 1]), (3, [2, 6, 0, 4])]
)
@pytest.mark.parametrize("priority", [False, True])
def test_pandas_quotas_and_legacy_draw(rank, expected, priority):
    reference, pool = streams()
    result = quota_sample(
        Dataset({}, reference),
        Dataset({"id": InfoRole(str)}, pool),
        strata=["stratum"],
        id_column="id",
        priority_column="cs" if priority else None,
        anchor_rank=rank,
    )
    quotas = result.quotas.data.set_index("stratum").sort_index()
    assert quotas["quota"].tolist() == expected
    assert quotas["cnt1"].sum() == len(reference)
    assert quotas["cnt2"].sum() == len(pool)
    assert quotas.loc["D", "p1"] == 0.1
    assert pd.isna(quotas.loc["C", "ratio"])
    assert isinstance(result.sample.roles["id"], InfoRole)
    assert result.sample.roles["id"].data_type is str
    picked = []
    for stratum, count in zip("ABCD", expected):
        if not count:
            continue
        rows = pool[pool["stratum"] == stratum]
        if priority:
            real_cs = rows[rows["cs"] == 1]
            if len(real_cs) >= count:
                picked.append(real_cs.sample(n=count, random_state=17))
            else:
                picked.extend(
                    [
                        real_cs,
                        rows[rows["cs"] == 0].sample(
                            n=count - len(real_cs), random_state=17
                        ),
                    ]
                )
        else:
            picked.append(rows.sample(n=count, random_state=17))
    pd.testing.assert_frame_equal(
        result.sample.data.sort_index(), pd.concat(picked).sort_index()
    )


@pytest.mark.parametrize("invalid", ["id", "stratum", "cs", "rank", "empty"])
def test_invalid_quota_inputs(invalid):
    reference, pool = streams()
    rank = 1
    if invalid == "id":
        pool["id"] = "duplicate"
    elif invalid in {"stratum", "cs"}:
        pool.loc[100, invalid] = None
    elif invalid == "rank":
        rank = 4
    else:
        pool = pool.iloc[:0]
    with pytest.raises(ValueError):
        quota_sample(
            Dataset({}, reference),
            Dataset({}, pool),
            strata=["stratum"],
            id_column="id",
            priority_column="cs",
            anchor_rank=rank,
        )


@pytest.mark.spark
def test_spark_quota_parity_and_repartition(spark_session):
    reference, pool = streams()
    # Two stratum columns and an explicitly named Spark index.
    reference["second"] = 1
    pool["second"] = 1
    spark_reference = Dataset({}, spark_session.createDataFrame(reference))
    spark_pool = spark_session.createDataFrame(pool.reset_index())
    roles = {"id": InfoRole(str)}
    args = {
        "strata": ["stratum", "second"],
        "id_column": "id",
        "priority_column": "cs",
    }
    expected = quota_sample(Dataset({}, reference), Dataset(roles, pool), **args)

    def invoke(partitions):
        indexed = spark_pool.repartition(partitions).pandas_api(
            index_col="source_index"
        )
        return quota_sample(spark_reference, Dataset(roles, indexed), **args)

    first = invoke(1)
    second = invoke(3)
    assert first.scale == expected.scale
    assert isinstance(first.sample.roles["id"], InfoRole)
    assert first.sample.roles["id"].data_type is str
    assert first.sample.raw_data.index.names == ["source_index"]
    actual_rows = first.sample.raw_data.to_spark(index_col="source_index").collect()
    assert {row.id for row in actual_rows} == {
        row.id for row in second.sample.data.select("id").collect()
    }
    assert all(pool.loc[row.source_index, "id"] == row.id for row in actual_rows)
    selected_counts = pd.Series([row.stratum for row in actual_rows]).value_counts()
    expected_counts = expected.quotas.data.set_index("stratum")["quota"].to_dict()
    assert {
        key: selected_counts.get(key, 0) for key in expected_counts
    } == expected_counts
    assert all(row.cs == 1 for row in actual_rows if row.stratum in {"B", "D"})
    assert {
        row.stratum: row.quota for row in first.quotas.data.collect()
    } == expected.quotas.data.set_index("stratum")["quota"].to_dict()


def tutorial_data():
    users = create_test_data(num_users=160, na_step=160, rs=17)
    return users.assign(preferred=(users["user_id"] % 4 == 0).astype(int))


def run_quota_notebook(input_path, output_dir, backend="pandas"):
    notebook = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "tutorials"
        / "QuotaSamplingTutorial.ipynb"
    )
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    namespace = {}
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        exec(compile(source, str(notebook), "exec"), namespace)
        if "parameters" in cell["metadata"].get("tags", []):
            namespace.update(
                INPUT_PATH=input_path,
                OUTPUT_DIR=output_dir,
                BACKEND=backend,
                PREFER_ROWS=True,
            )
    return SimpleNamespace(**namespace)


def test_quota_notebook_with_default_data(tmp_path):
    run_quota_notebook(None, tmp_path)
    assert (tmp_path / "enrichment.parquet").is_file()
    assert not pd.read_parquet(tmp_path / "analysis.parquet").empty


def test_quota_notebook_parquet(tmp_path):
    source = tmp_path / "input.parquet"
    data = tutorial_data()
    data.to_parquet(source)
    output = tmp_path / "output"
    notebook = run_quota_notebook(source, output)
    enrichment = pd.read_parquet(output / "enrichment.parquet")
    analysis = pd.read_parquet(output / "analysis.parquet")
    reference, pool = notebook.pandas_groups(data)
    assert enrichment.columns.tolist() == notebook.ENRICHMENT_COLUMNS
    assert analysis.columns.tolist() == notebook.ANALYSIS_COLUMNS
    assert enrichment["user_id"].tolist() == analysis["user_id"].tolist()
    assert enrichment["user_id"].is_unique
    assert set(enrichment["user_id"]) <= set(pool["user_id"])
    assert not set(reference["user_id"]) & set(enrichment["user_id"])
    full_codes = pd.qcut(data["pre_spends"], 5, labels=False, duplicates="drop")
    assert (reference["pre_spends_bin"] == 1 + full_codes.loc[reference.index]).all()
    assert (pool["pre_spends_bin"] == 1 + full_codes.loc[pool.index]).all()


def test_tied_anchors_and_truncation():
    reference = Dataset({}, pd.DataFrame({"stratum": list("AAAABBCCCCC")}))
    pool = Dataset(
        {},
        pd.DataFrame({"stratum": list("AABCCCCCCCCC"), "id": range(12)}),
    )
    result = quota_sample(reference, pool, strata=["stratum"], id_column="id")
    quotas = result.quotas.data.set_index("stratum")
    assert quotas.loc["A", "argm"] == 1
    assert quotas["quota"].to_dict() == {"A": 2, "B": 1, "C": 2}
    assert quotas.loc["C", "goal"] == pytest.approx(2.5)


@pytest.mark.spark
def test_spark_quota_notebook_parquet(spark_session, tmp_path):
    source = tmp_path / "input.parquet"
    data = tutorial_data()
    data.to_parquet(source)
    output = tmp_path / "output"
    notebook = run_quota_notebook(source, output, backend="spark")
    enrichment = pd.read_parquet(output / "enrichment.parquet")
    analysis = pd.read_parquet(output / "analysis.parquet")
    assert not enrichment.empty
    assert enrichment.columns.tolist() == notebook.ENRICHMENT_COLUMNS
    assert analysis.columns.tolist() == notebook.ANALYSIS_COLUMNS
    assert set(enrichment["user_id"]) == set(analysis["user_id"])
    assert enrichment["user_id"].is_unique
    assert set(enrichment["user_id"]) <= set(data.loc[data["treat"] == 0, "user_id"])


@pytest.mark.parametrize(
    "engine", ["pandas", pytest.param("spark", marks=pytest.mark.spark)]
)
def test_mixed_integer_and_float_keys_rejected(engine, request):
    # Promoting the pool keys to float would merge two distinct strata.
    reference = pd.DataFrame({"stratum": [float(2**53)]})
    pool = pd.DataFrame({"stratum": [2**53, 2**53 + 1], "id": [0, 1]})
    if engine == "spark":
        spark_session = request.getfixturevalue("spark_session")
        reference = spark_session.createDataFrame(reference)
        pool = spark_session.createDataFrame(pool)
    with pytest.raises(ValueError, match="incompatible stratum"):
        quota_sample(
            Dataset({}, reference),
            Dataset({}, pool),
            strata=["stratum"],
            id_column="id",
        )


@pytest.mark.spark
def test_encoded_strings_are_not_binary_priority(spark_session):
    reference = Dataset({}, pd.DataFrame({"stratum": [1]}))
    pool = Dataset(
        {},
        spark_session.createDataFrame(
            [(1, 1, "low"), (1, 2, "high")], ["stratum", "id", "priority"]
        ),
        backend=BackendsEnum.pandas,
    )
    assert set(pool.data["priority"]) == {0, 1}
    with pytest.raises(ValueError, match="priority_column"):
        quota_sample(
            reference,
            pool,
            strata=["stratum"],
            id_column="id",
            priority_column="priority",
        )
