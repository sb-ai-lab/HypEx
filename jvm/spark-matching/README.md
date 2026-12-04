# Scala shuffle matching

The optional Scala engine runs donor and query routing and bucket-pair search on Spark executors. Both operations call FAISS `IndexFlatL2` through JNI.

## Build

The [Scala matching wheel workflow](../../.github/workflows/scala-wheel.yml) targets Linux x86-64 with glibc 2.28 or newer. Push to the `dev/scala_matching` branch to build a test wheel directly from that branch. The workflow also runs on Scala matching pull requests and supports manual dispatch once it is available on the default branch. Download the `hypex-scala-linux-x86-64` artifact after the build. The workflow compiles against Spark 3.5.7 and Scala 2.12 and checks the installed wheel with local Spark.

Use JDK 11 or 17 and the jars from the target Spark distribution, including the Scala compiler and its matching library. The FAISS headers and shared library must come from the same FAISS release and build. Build on the target OS and CPU architecture.

To build a wheel on a compatible build host, install `build` and the version of `setuptools` pinned in `pyproject.toml`. Install `auditwheel` and `patchelf` on Linux or `delocate` on macOS. Use the following command with the FAISS and OpenMP files from the build environment.

```bash
JAVA_HOME=/path/to/jdk \
SPARK_JARS_DIR=/path/to/spark/jars \
FAISS_INCLUDE_DIR=/path/to/include \
FAISS_LIBRARY=/path/to/libfaiss.so \
FAISS_OPENMP_LIBRARY=/path/to/libgomp.so.1 \
bash jvm/spark-matching/build-wheel.sh
```

`FAISS_INCLUDE_DIR` contains `faiss/IndexFlat.h`. On macOS, set the library variables to the corresponding `.dylib` files. If `SPARK_JARS_DIR` is omitted, the script uses the JARs from the installed PySpark package. Set `PYTHON` to select that installation. Set `FAISS_NOTICES_DIR` if the FAISS license and third-party notices are stored outside the include directory.

The wheel in `dist/scala/` includes the JAR, FAISS JNI and its bundled native dependencies. The build records the Spark version used for the JAR. Linux repair defaults to `manylinux_2_28` for the build architecture and accepts `HYPEX_MANYLINUX_PLATFORM` for a different target supported by the compiled binaries. The ordinary Python wheel build remains available through `python -m build`. To build only the JAR and JNI for manual deployment, run `build.sh` with the same variables and an output directory.

## Run

Install the Scala-enabled wheel in the notebook environment. Use a fresh kernel before Spark starts. The example assumes a Linux x86-64 YARN cluster and an existing Python runtime on executors.

```python
from hypex import Matching
from hypex.spark_matching import start_scala_matching

spark = start_scala_matching(spark_options={"spark.master": "yarn"}, verify=True)
# Create ds in this Spark session.
result = Matching().execute(ds)
```

The adapter locates the installed assets and lets Spark distribute the JAR, native runtime archive and HypEx Python code. It selects `MatchingConfig.FAISS_FIT_MODE = "scala"`. Pass existing Spark options in `spark_options`. Launcher options such as existing `--jars`, `--archives`, and library paths are merged with the supplied paths. If a platform already started the JVM for the notebook, use the platform's Spark startup configuration.

With `verify=True`, Spark imports HypEx and FAISS in a Python worker and runs Scala routing and JNI search on two queries. You can repeat the check with `check_scala_matching(spark)`. For a standalone notebook launch, copy [spark_matching.py](../../hypex/spark_matching.py) and use `%run ./spark_matching.py` in place of the import.

### Kubernetes

From a notebook running classic PySpark in client mode, pass the Spark settings you already use on Kubernetes. These include the `k8s://` master, the executor image, and any networking and authentication settings required by the cluster.

```python
spark = start_scala_matching(spark_options=existing_kubernetes_options, verify=True)
```

Spark delivers the native runtime through `spark.archives`. The JNI loader resolves the library through Spark's extracted files. The notebook wheel must match the OS and CPU architecture of the executors. The executor image or existing Spark configuration supplies the Python interpreter and dependencies. When using a preinstalled native runtime, pass `executor_library_path` and make its directory available to the executor JVM through the image or Spark settings.

### Existing Python environments and overrides

- **Python runtime.** The worker interpreter and dependencies come from your existing PySpark configuration. If you need to distribute those as well, create a compatible environment archive, for example with `conda-pack -n my-spark-env -o python-env.tar.gz`. On YARN and Kubernetes, pass it as `python_archive="/path/python-env.tar.gz#environment"`. The adapter selects `./environment/bin/python` unless you supply `spark.pyspark.python`. Both environments need the same Python minor version.
- **Manual paths.** Pass `jar_path` and `native_dir` to use a custom build. Pass `wheel_path` to send the Python code from a specific HypEx wheel.
- **Other distributed Spark managers.** Install the native libraries on executors, for example in their image, and pass the existing `executor_library_path`. Local mode uses the bundled libraries directly.

For manual startup, add the JAR with `--jars`. Use `--driver-library-path` and `spark.executor.extraLibraryPath` for the directories with JNI and its dependencies. Set `MatchingConfig.FAISS_FIT_MODE = "scala"` in Python.

The default mode is `shuffle`, which uses Python. The `scala` mode uses `FAISS_CHUNK_SIZE` for centroid routing and donor index construction, and `FAISS_JVM_THREADS` for the number of FAISS threads per task. Each bucket pair submits all its queries in one FAISS search call.

Scala matching estimates its memory budgets from the Spark session for [adaptive bucket selection](bucket-selection.md).

Run the small parity and integration tests with the JAR and native library configured.

```bash
PYSPARK_SUBMIT_ARGS='--jars /path/to/output/hypex-spark-matching.jar --driver-library-path /path/to/output pyspark-shell' \
HYPEX_TEST_SCALA_MATCHING=1 pytest -q \
  tests/dataset_spark_backend/test_scala_matching.py \
  tests/dataset_spark_backend/test_matching_spark.py::test_matching_spark_matches_pandas
```
