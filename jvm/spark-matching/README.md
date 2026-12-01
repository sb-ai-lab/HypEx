# Scala shuffle matching

The optional Scala engine runs donor and query routing and bucket-pair search on Spark executors. Both operations call FAISS `IndexFlatL2` through JNI.

## Build

Use JDK 11 or 17 and the jars from the target Spark distribution, including the Scala compiler and its matching library. The FAISS headers and shared library must come from the same FAISS release and build. Build on the target OS and CPU architecture.

```bash
JAVA_HOME=/path/to/jdk \
SPARK_JARS_DIR=/path/to/spark/jars \
FAISS_INCLUDE_DIR=/path/to/include \
FAISS_LIBRARY=/path/to/libfaiss.so \
FAISS_OPENMP_LIBRARY=/path/to/libgomp.so.1 \
bash jvm/spark-matching/build.sh /path/to/output
```

`FAISS_INCLUDE_DIR` contains `faiss/IndexFlat.h`. On macOS, set the library variables to the corresponding `.dylib` files. If `SPARK_JARS_DIR` is omitted, the script uses the jars from the installed PySpark package. Set `PYTHON` to select that installation.

## Run

Add `hypex-spark-matching.jar` to Spark with `--jars`. Put the JNI library and its FAISS and OpenMP dependencies on the driver and executor library paths before starting Spark. Use `--driver-library-path` for the driver and `spark.executor.extraLibraryPath` for distributed executors. Then select Scala in Python.

```python
from hypex.config import MatchingConfig

MatchingConfig.FAISS_FIT_MODE = "scala"
```

The default mode is `shuffle`, which uses Python. The `scala` mode uses `FAISS_CHUNK_SIZE` for batch size and `FAISS_JVM_THREADS` for the number of FAISS threads per task.

Run the small parity and integration tests with the JAR and native library configured.

```bash
PYSPARK_SUBMIT_ARGS='--jars /path/to/output/hypex-spark-matching.jar --driver-library-path /path/to/output pyspark-shell' \
HYPEX_TEST_SCALA_MATCHING=1 pytest -q \
  tests/dataset_spark_backend/test_scala_matching.py \
  tests/dataset_spark_backend/test_matching_spark.py::test_matching_spark_matches_pandas
```
