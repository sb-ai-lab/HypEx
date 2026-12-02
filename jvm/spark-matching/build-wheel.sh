#!/usr/bin/env bash
set -euo pipefail

python="${PYTHON:-python3}"
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$source_dir/../.." && pwd)"
destination="${1:-$repo/dist/scala}"
workspace="$(mktemp -d)"
trap 'rm -rf "$workspace"' EXIT

mkdir -p "$destination" "$workspace/project" "$workspace/wheel"
project="$workspace/project"
cp "$repo/pyproject.toml" "$repo/README.md" "$repo/LICENSE" "$project/"
cp -R "$repo/hypex" "$project/"
cp "$source_dir/wheel_setup.py" "$project/setup.py"

runtime="$project/hypex/_spark_runtime"
mkdir -p "$runtime/native"
spark_jars="${SPARK_JARS_DIR:-$("$python" -c 'from pathlib import Path; import pyspark; print(Path(pyspark.__file__).parent / "jars")')}"
SPARK_JARS_DIR="$spark_jars" PYTHON="$python" bash "$source_dir/build.sh" "$runtime"
mv "$runtime"/libhypex_faiss.* "$runtime/native/"
"$python" - "$spark_jars" > "$runtime/spark-version.txt" <<'PY'
import re
import sys
from pathlib import Path

versioned_jars = list(Path(sys.argv[1]).glob("spark-sql_*-*.jar"))
if len(versioned_jars) != 1:
    raise SystemExit("Use a Spark JAR directory containing exactly one spark-sql JAR.")
print(re.fullmatch(r"spark-sql_[^-]+-(.+)\.jar", versioned_jars[0].name)[1])
PY

for notice in LICENSE THIRD_PARTY_NOTICES; do
    if [[ -f "${FAISS_NOTICES_DIR:-$FAISS_INCLUDE_DIR}/$notice" ]]; then
        cp "${FAISS_NOTICES_DIR:-$FAISS_INCLUDE_DIR}/$notice" "$runtime/faiss-$notice.txt"
    fi
done

"$python" -m build --wheel --no-isolation --outdir "$workspace/wheel" "$project"
wheel=("$workspace"/wheel/*.whl)

case "$(uname -s)" in
    Linux)
        linker_dirs="$(dirname "$FAISS_LIBRARY"):$(dirname "$FAISS_OPENMP_LIBRARY")"
        LD_LIBRARY_PATH="$linker_dirs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            "$python" -m auditwheel repair \
            --plat "${HYPEX_MANYLINUX_PLATFORM:-manylinux_2_28_$(uname -m)}" \
            --wheel-dir "$destination" "${wheel[0]}"
        ;;
    Darwin)
        "$python" -m delocate.cmd.delocate_wheel --sanitize-rpaths \
            --require-archs "$(uname -m)" -w "$destination" "${wheel[0]}"
        ;;
esac
