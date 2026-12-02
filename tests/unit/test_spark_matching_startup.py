import os
import shlex
import tarfile
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

import pytest

import hypex
from hypex import spark_matching
from hypex.config import MatchingConfig


def test_yarn_startup_keeps_settings_and_stages_artifacts(tmp_path, monkeypatch):
    pyspark = pytest.importorskip("pyspark")
    from pyspark import sql

    jar = tmp_path / "matching.jar"
    jar.touch()
    native = tmp_path / "native"
    native.mkdir()
    for name in ("libhypex_faiss.dylib", "libhypex_faiss.so", "libfaiss.so.1"):
        (native / name).touch()
    wheel = tmp_path / "hypex-2.0.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel payload")
    monkeypatch.setenv("PYSPARK_PYTHON", "/previous/python")
    monkeypatch.delenv("PYSPARK_GATEWAY_PORT", raising=False)
    monkeypatch.setattr(pyspark.SparkContext, "_gateway", None)
    monkeypatch.setattr(MatchingConfig, "FAISS_FIT_MODE", "shuffle")
    submit_args = (
        "--master yarn --jars /existing.jar --driver-library-path /existing/lib "
        "--conf spark.executor.instances=3 pyspark-shell"
    )
    monkeypatch.setenv("PYSPARK_SUBMIT_ARGS", submit_args)
    session = object()
    staged = []

    class Builder:
        def config(self, *, map):
            assert map["spark.master"] == "yarn"
            assert map["spark.jars"] == f"/existing.jar,{jar.as_uri()}"
            assert map["spark.driver.extraLibraryPath"] == (
                f"/existing/lib{os.pathsep}{native}"
            )
            archives = map["spark.yarn.dist.archives"].split(",")
            assert archives[:2] == [
                "hdfs:///extra.tar.gz#extra",
                "hdfs:///environment.tar.gz#env",
            ]
            archive_uri = urlsplit(archives[2])
            assert archive_uri.fragment == "hypex_scala_native"
            native_archive = Path(unquote(archive_uri.path))
            with tarfile.open(native_archive) as bundle:
                assert sorted(bundle.getnames()) == sorted(
                    path.name for path in native.iterdir()
                )
            assert map["spark.executor.extraLibraryPath"] == "./hypex_scala_native"
            python_zip = Path(unquote(urlsplit(map["spark.submit.pyFiles"]).path))
            assert python_zip.suffix == ".zip"
            assert python_zip.read_bytes() == wheel.read_bytes()
            staged.extend([native_archive, python_zip])
            assert map["spark.pyspark.python"] == "./env/bin/python"
            assert os.environ["PYSPARK_PYTHON"] == "./env/bin/python"
            assert shlex.split(os.environ["PYSPARK_SUBMIT_ARGS"]) == [
                "--conf",
                "spark.executor.instances=3",
                "pyspark-shell",
            ]
            return self

        def getOrCreate(self):
            return session

    verified = []
    monkeypatch.setattr(sql, "SparkSession", SimpleNamespace(builder=Builder()))
    monkeypatch.setattr(spark_matching, "check_scala_matching", verified.append)
    cleanup = []
    monkeypatch.setattr(spark_matching.atexit, "register", cleanup.append)

    config = {"spark.yarn.dist.archives": "hdfs:///extra.tar.gz#extra"}
    try:
        result = spark_matching.start_scala_matching(
            jar_path=jar,
            native_dir=native,
            spark_options=config,
            python_archive="hdfs:///environment.tar.gz#env",
            wheel_path=wheel,
            verify=True,
        )
        assert result is session and verified == [session]
        assert MatchingConfig.FAISS_FIT_MODE == "scala"
        assert os.environ["PYSPARK_PYTHON"] == "/previous/python"
        assert os.environ["PYSPARK_SUBMIT_ARGS"] == submit_args
        assert config == {"spark.yarn.dist.archives": "hdfs:///extra.tar.gz#extra"}
        assert all(path.exists() for path in staged)
    finally:
        for release in cleanup:
            release()


def test_startup_requires_a_fresh_gateway(monkeypatch):
    pyspark = pytest.importorskip("pyspark")
    monkeypatch.setattr(pyspark.SparkContext, "_gateway", object())
    with pytest.raises(RuntimeError, match="Restart the notebook kernel"):
        spark_matching.start_scala_matching(jar_path="unused", native_dir="unused")


@pytest.mark.parametrize(
    ("master", "archive_key", "executor_library_path"),
    [
        ("yarn", "spark.yarn.dist.archives", None),
        ("k8s://https://api.example:443", "spark.archives", None),
        ("k8s://https://api.example:443", "spark.archives", "/opt/hypex/native"),
    ],
)
def test_startup_uses_bundled_runtime_and_python(
    tmp_path, monkeypatch, master, archive_key, executor_library_path
):
    pyspark = pytest.importorskip("pyspark")
    from pyspark import sql

    package = tmp_path / "hypex"
    runtime = package / "_spark_runtime"
    native = runtime / "native"
    native.mkdir(parents=True)
    for name in ("libhypex_faiss.so", "libhypex_faiss.dylib"):
        (native / name).touch()
    (runtime / "hypex-spark-matching.jar").touch()
    (runtime / "spark-version.txt").write_text(pyspark.__version__)
    (package / "__init__.py").touch()
    (package / "spark_matching.py").touch()
    libraries = tmp_path / "hypex.libs"
    libraries.mkdir()
    (libraries / "libfaiss-hash.so").touch()
    monkeypatch.setattr(hypex, "__file__", str(package / "__init__.py"))
    monkeypatch.setattr(pyspark.SparkContext, "_gateway", None)
    monkeypatch.setattr(MatchingConfig, "FAISS_FIT_MODE", "shuffle")
    monkeypatch.delenv("PYSPARK_GATEWAY_PORT", raising=False)
    monkeypatch.delenv("PYSPARK_SUBMIT_ARGS", raising=False)
    monkeypatch.setattr(spark_matching, "check_scala_matching", lambda _: None)
    cleanup = []
    monkeypatch.setattr(spark_matching.atexit, "register", cleanup.append)
    session = object()

    class Builder:
        def config(self, *, map):
            assert map["spark.master"] == master
            assert map["spark.jars"] == (runtime / "hypex-spark-matching.jar").as_uri()
            assert map["spark.driver.extraLibraryPath"] == str(native)
            assert map["spark.pyspark.python"] == "./environment/bin/python"
            archives = map[archive_key].split(",")
            assert archives[:2] == [
                "hdfs:///existing.tar.gz#existing",
                "hdfs:///env.tar.gz#environment",
            ]
            if executor_library_path:
                assert len(archives) == 2
                assert map["spark.executor.extraLibraryPath"] == executor_library_path
                assert "spark.hypex.nativeArchiveLibrary" not in map
            else:
                assert len(archives) == 3
                uri = urlsplit(archives[2])
                assert uri.fragment == "hypex_scala_native"
                with tarfile.open(Path(unquote(uri.path))) as bundle:
                    assert "hypex.libs/libfaiss-hash.so" in bundle.getnames()
                    assert (
                        "hypex/_spark_runtime/native/libhypex_faiss.so"
                        in bundle.getnames()
                    )
                native_path = "hypex_scala_native/hypex/_spark_runtime/native"
                if master == "yarn":
                    assert map["spark.executor.extraLibraryPath"] == f"./{native_path}"
                else:
                    assert "spark.yarn.dist.archives" not in map
                    assert "spark.executor.extraLibraryPath" not in map
                    assert "spark.executorEnv.LD_LIBRARY_PATH" not in map
                    assert map["spark.hypex.nativeArchiveLibrary"] in {
                        f"{native_path}/libhypex_faiss.so",
                        f"{native_path}/libhypex_faiss.dylib",
                    }
            with ZipFile(map["spark.submit.pyFiles"]) as sources:
                assert sources.namelist() == [
                    "hypex/__init__.py",
                    "hypex/spark_matching.py",
                ]
            return self

        def getOrCreate(self):
            return session

    monkeypatch.setattr(sql, "SparkSession", SimpleNamespace(builder=Builder()))
    try:
        assert (
            spark_matching.start_scala_matching(
                spark_options={
                    "spark.master": master,
                    archive_key: "hdfs:///existing.tar.gz#existing",
                },
                python_archive="hdfs:///env.tar.gz#environment",
                executor_library_path=executor_library_path,
                verify=True,
            )
            is session
        )
        assert MatchingConfig.FAISS_FIT_MODE == "scala"
    finally:
        for release in cleanup:
            release()
