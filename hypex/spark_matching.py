"""Start a classic PySpark notebook session for HypEx Scala matching."""

from __future__ import annotations

import atexit
import os
import re
import shlex
import shutil
import sys
import tarfile
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Mapping
from zipfile import ZIP_DEFLATED, ZipFile

if TYPE_CHECKING:
    from pyspark.sql import SparkSession

__all__ = ["check_scala_matching", "start_scala_matching"]

_NATIVE_ARCHIVE = "hypex_scala_native"
_RUNTIME_DIR = "_spark_runtime"
_SUBMIT_KEYS = {
    "--master": "spark.master",
    "--deploy-mode": "spark.submit.deployMode",
    "--jars": "spark.jars",
    "--py-files": "spark.submit.pyFiles",
    "--archives": "spark.archives",
    "--driver-library-path": "spark.driver.extraLibraryPath",
}
_MERGE_SEPARATOR = {
    "spark.jars": ",",
    "spark.submit.pyFiles": ",",
    "spark.archives": ",",
    "spark.yarn.dist.archives": ",",
    "spark.driver.extraLibraryPath": os.pathsep,
    "spark.executor.extraLibraryPath": os.pathsep,
}


def _add_option(options: dict[str, Any], key: str, value: str) -> None:
    separator = _MERGE_SEPARATOR[key]
    previous = str(options[key]).split(separator) if options.get(key) else []
    options[key] = separator.join(dict.fromkeys([*previous, *value.split(separator)]))


def _take_submit_options(args: str, options: dict[str, Any]) -> str:
    """Merge the settings owned by the adapter and forward all other arguments."""
    forwarded = []
    tokens = iter(shlex.split(args))
    for token in tokens:
        if token == "pyspark-shell":
            forwarded.extend([token, *tokens])
            break
        flag, has_value, value = token.partition("=")
        if flag in _SUBMIT_KEYS or flag == "--conf":
            if not has_value:
                value = next(tokens, None)
                if value is None:
                    raise ValueError(
                        f"Missing value for {flag} in PYSPARK_SUBMIT_ARGS."
                    )
            if flag == "--conf":
                key, _, setting = value.partition("=")
            else:
                key, setting = _SUBMIT_KEYS[flag], value
            if key in _MERGE_SEPARATOR:
                _add_option(options, key, setting)
                continue
            if key in {
                "spark.master",
                "spark.remote",
                "spark.submit.deployMode",
                "spark.pyspark.python",
            }:
                options[key] = setting
                continue
            forwarded.extend([flag, value])
        else:
            forwarded.append(token)
    return shlex.join(forwarded or ["pyspark-shell"])


def _pack_native(
    native_dir: Path, archive: Path, package_dir: Path | None = None
) -> str:
    with tarfile.open(archive, "w:gz", dereference=True) as bundle:
        if package_dir is not None:
            # Keep paths relative to the wheel root for the repaired linker paths.
            wheel_root = package_dir.parent
            for path in (
                native_dir,
                wheel_root / "hypex.libs",
                package_dir / ".dylibs",
            ):
                if path.is_dir():
                    bundle.add(path, arcname=path.relative_to(wheel_root).as_posix())
            subdir = native_dir.relative_to(wheel_root).as_posix()
            return f"{_NATIVE_ARCHIVE}/{subdir}"
        for library in sorted(native_dir.iterdir()):
            if library.is_file() and (
                library.name.endswith((".so", ".dylib")) or ".so." in library.name
            ):
                bundle.add(library, arcname=library.name)
    return _NATIVE_ARCHIVE


def _pack_python(package_dir: Path, archive: Path) -> None:
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for source in sorted(package_dir.rglob("*.py")):
            bundle.write(source, source.relative_to(package_dir.parent).as_posix())


def _restore_env(name: str, value: str | None) -> None:
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


def start_scala_matching(
    *,
    jar_path: str | Path | None = None,
    native_dir: str | Path | None = None,
    spark_options: Mapping[str, Any] | None = None,
    python_archive: str | Path | None = None,
    wheel_path: str | Path | None = None,
    executor_library_path: str | None = None,
    verify: bool = False,
) -> SparkSession:
    """Start Spark and select HypEx's Scala matching mode.

    Call in a fresh notebook kernel, before PySpark launches its JVM. Use
    `spark_options` for the existing Spark configuration, including `spark.master`
    on a cluster. The Scala wheel supplies the JAR and native libraries and
    ships the installed HypEx Python code to workers. Use `jar_path` and
    `native_dir` to override the packaged artifacts with driver-local paths.

    On YARN and Kubernetes, Spark distributes the native libraries from
    `native_dir`. For Kubernetes, the bundled libraries must match the executor
    OS and architecture. Pass `executor_library_path` for preinstalled libraries
    or when using another cluster manager. Local mode uses the driver's libraries.

    `python_archive` is an optional packed Python environment for YARN and
    Kubernetes. It accepts a local path or a URI, optionally ending in `#alias`. Workers use
    `./alias/bin/python` unless `spark.pyspark.python` is supplied. `wheel_path`
    ships a pure-Python HypEx wheel, with dependencies installed in the selected
    environment. Install the same wheel in the notebook environment beforehand.

    `verify` also checks a Python worker and executes a tiny JNI search on Spark.
    """
    from pyspark import SparkContext
    from pyspark import __version__ as spark_version
    from pyspark.sql import SparkSession

    import hypex
    from hypex.config import MatchingConfig
    from hypex.extensions._spark_matching import SparkShuffleMatching

    options = dict(spark_options or {})
    submit_args = os.environ.get("PYSPARK_SUBMIT_ARGS")
    forwarded = _take_submit_options(submit_args or "pyspark-shell", options)
    if (
        "spark.remote" in options
        or "SPARK_REMOTE" in os.environ
        or "SPARK_CONNECT_MODE_ENABLED" in os.environ
    ):
        raise ValueError(
            "Scala matching requires classic PySpark with a local gateway."
        )
    if SparkContext._gateway is not None or "PYSPARK_GATEWAY_PORT" in os.environ:
        raise RuntimeError(
            "Restart the notebook kernel before setting up Scala matching."
        )
    if options.get("spark.submit.deployMode") == "cluster":
        raise ValueError("Start a client-mode Spark session from the notebook.")

    master = str(options.get("spark.master") or os.environ.get("MASTER", "local[*]"))
    options["spark.master"] = master
    is_local = master == "local" or master.startswith("local[")
    is_yarn = master == "yarn"
    is_kubernetes = master.startswith("k8s://")
    archive_key = "spark.yarn.dist.archives" if is_yarn else "spark.archives"
    has_executor_libraries = executor_library_path or options.get(
        "spark.executor.extraLibraryPath"
    )
    if (
        not is_yarn
        and not is_local
        and not is_kubernetes
        and not has_executor_libraries
    ):
        raise ValueError("Set executor_library_path for this Spark cluster manager.")
    if python_archive is not None and not (is_yarn or is_kubernetes):
        raise ValueError(
            "For this cluster manager, set Python archives in spark_options."
        )

    package_dir = Path(hypex.__file__).resolve().parent
    runtime = package_dir / _RUNTIME_DIR
    bundled_native = native_dir is None
    bundled = jar_path is None or bundled_native
    if bundled:
        metadata = runtime / "spark-version.txt"
        if not metadata.is_file():
            raise FileNotFoundError(
                "Install a HypEx wheel with Scala matching for this platform, "
                "or pass both jar_path and native_dir."
            )
        expected = metadata.read_text(encoding="utf-8").strip()
        if expected.split(".")[:2] != spark_version.split(".")[:2]:
            raise ValueError(
                f"Bundled Scala matching targets Spark {expected}. "
                f"The notebook uses PySpark {spark_version}."
            )
    jar = (
        runtime / "hypex-spark-matching.jar"
        if jar_path is None
        else Path(jar_path).expanduser().resolve(strict=True)
    )
    if not jar.is_file() or jar.suffix != ".jar":
        raise ValueError("jar_path must point to hypex-spark-matching.jar.")
    native = (
        runtime / "native"
        if native_dir is None
        else Path(native_dir).expanduser().resolve(strict=True)
    )
    suffix = "dylib" if sys.platform == "darwin" else "so"
    library = f"libhypex_faiss.{suffix}"
    if not (native / library).is_file():
        raise FileNotFoundError(f"{library} was not found in {native}.")
    _add_option(options, "spark.jars", jar.as_uri())
    _add_option(options, "spark.driver.extraLibraryPath", str(native))

    previous_python = os.environ.get("PYSPARK_PYTHON")
    python_exec = options.get("spark.pyspark.python", previous_python)
    if is_local and not python_exec:
        python_exec = sys.executable
    if python_archive is not None:
        source, _, alias = str(python_archive).partition("#")
        alias = alias or "hypex_python"
        if not source or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", alias):
            raise ValueError(
                "Use a Python archive path with an optional #directory alias."
            )
        if "://" not in source:
            source = Path(source).expanduser().resolve(strict=True).as_uri()
        _add_option(options, archive_key, f"{source}#{alias}")
        python_exec = options.get("spark.pyspark.python") or f"./{alias}/bin/python"
    if python_exec:
        options["spark.pyspark.python"] = python_exec

    staging = None
    spark = None
    try:
        ship_yarn_native = is_yarn and not executor_library_path
        ship_kubernetes_native = is_kubernetes and not has_executor_libraries
        ship_python = wheel_path is not None or bundled
        if ship_yarn_native or ship_kubernetes_native or ship_python:
            staging = TemporaryDirectory(prefix="hypex-scala-")
            staged = Path(staging.name)
            if ship_yarn_native or ship_kubernetes_native:
                archive = staged / f"{_NATIVE_ARCHIVE}.tar.gz"
                archive_dir = _pack_native(
                    native, archive, package_dir if bundled_native else None
                )
                archive_uri = f"{archive.as_uri()}#{_NATIVE_ARCHIVE}"
                _add_option(options, archive_key, archive_uri)
                if ship_kubernetes_native:
                    options["spark.hypex.nativeArchiveLibrary"] = (
                        f"{archive_dir}/{library}"
                    )
                else:
                    executor_library_path = f"./{archive_dir}"
            if wheel_path is not None:
                wheel = Path(wheel_path).expanduser().resolve(strict=True)
                wheel_name = wheel.name.lower()
                if not (
                    wheel_name.startswith("hypex-")
                    and "-py3-none-" in wheel_name
                    and wheel_name.endswith(".whl")
                ):
                    raise ValueError("wheel_path must be a pure-Python HypEx wheel.")
                # Spark places .zip files on PYTHONPATH. A pure-Python wheel is a ZIP.
                python_zip = staged / f"{wheel.stem}.zip"
                shutil.copyfile(wheel, python_zip)
                _add_option(options, "spark.submit.pyFiles", str(python_zip))
            elif bundled:
                python_zip = staged / "hypex-scala-python.zip"
                _pack_python(package_dir, python_zip)
                _add_option(options, "spark.submit.pyFiles", str(python_zip))
        if executor_library_path:
            _add_option(
                options, "spark.executor.extraLibraryPath", executor_library_path
            )

        os.environ["PYSPARK_SUBMIT_ARGS"] = forwarded
        if python_exec:
            os.environ["PYSPARK_PYTHON"] = str(python_exec)
        spark = SparkSession.builder.config(map=options).getOrCreate()
        if verify:
            check_scala_matching(spark)
        else:
            SparkShuffleMatching(spark, batch_size=2, threads=1).close()
        if staging is not None:
            atexit.register(staging.cleanup)
        MatchingConfig.FAISS_FIT_MODE = "scala"
        return spark
    except BaseException:
        if spark is not None:
            with suppress(Exception):
                spark.stop()
        if staging is not None:
            staging.cleanup()
        raise
    finally:
        _restore_env("PYSPARK_SUBMIT_ARGS", submit_args)
        _restore_env("PYSPARK_PYTHON", previous_python)


def check_scala_matching(spark: SparkSession) -> None:
    """Check driver JNI, a Python worker, and routing and search on executors."""
    import numpy as np

    from hypex.extensions._spark_matching import SparkShuffleMatching

    def check_worker(_):
        from importlib import import_module

        import_module("hypex")
        import_module("faiss")
        return True

    def buckets(frame):
        return frame.selectExpr(
            "_cluster",
            "cast(0 as bigint) as c_buckets",
            "cast(0 as bigint) as t_buckets",
            "index",
            "_features",
        )

    session = spark.newSession()
    session.conf.set("spark.sql.shuffle.partitions", "2")
    engine = SparkShuffleMatching(session, batch_size=2, threads=1)
    try:
        context = session.sparkContext
        context.parallelize([0], 1).map(check_worker).collect()
        features = "index long, _features array<float>"
        donors = session.createDataFrame(
            context.parallelize([(10, [0.0]), (20, [10.0])], 2), features
        )
        queries = session.createDataFrame(
            context.parallelize([(1, [0.5]), (2, [9.5])], 2), features
        )
        engine.set_centroids(np.array([[0.0], [10.0]], dtype=np.float32))
        routed_donors = engine.route_donors(donors)
        routed_queries = engine.route_queries(queries, 1).selectExpr(
            "index", "_features", "explode(_cluster) as _cluster"
        )
        result = engine.search_pairs(
            buckets(routed_donors), buckets(routed_queries), 1
        ).collect()
        pairs = sorted((row["index"], row["nids"]) for row in result)
        if pairs != [(1, 10), (2, 20)]:
            raise RuntimeError(f"Scala matching smoke test returned {pairs}.")
    finally:
        engine.close()
