#!/usr/bin/env bash
set -euo pipefail

: "${JAVA_HOME:?Set JAVA_HOME to the JDK used by Spark}"
: "${FAISS_INCLUDE_DIR:?Set FAISS_INCLUDE_DIR to the directory containing faiss/IndexFlat.h}"
: "${FAISS_LIBRARY:?Set FAISS_LIBRARY to the FAISS shared library}"
: "${FAISS_OPENMP_LIBRARY:?Set FAISS_OPENMP_LIBRARY to the OpenMP library used by FAISS}"

source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
output_dir="${1:-$source_dir/build}"
spark_jars="${SPARK_JARS_DIR:-$("${PYTHON:-python3}" -c 'from pathlib import Path; import pyspark; print(Path(pyspark.__file__).parent / "jars")')}"
work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT

mkdir -p "$output_dir" "$work_dir/classes"
"$JAVA_HOME/bin/javac" --release 8 -classpath "$spark_jars/*" -d "$work_dir/classes" \
    "$source_dir/src/main/java/hypex/matching/NativeFaiss.java"
"$JAVA_HOME/bin/java" -Dscala.usejavacp=true -cp "$spark_jars/*" scala.tools.nsc.Main \
    -classpath "$spark_jars/*:$work_dir/classes" -target:jvm-1.8 \
    -d "$work_dir/classes" "$source_dir/src/main/scala/hypex/matching/ShuffleMatching.scala"
"$JAVA_HOME/bin/jar" cf "$work_dir/hypex-spark-matching.jar" -C "$work_dir/classes" .

case "$(uname -s)" in
    Darwin)
        jni_platform=darwin
        library_name=libhypex_faiss.dylib
        linker_flags=(-dynamiclib -Wl,-rpath,@loader_path -Wl,-headerpad_max_install_names)
        ;;
    Linux)
        jni_platform=linux
        library_name=libhypex_faiss.so
        linker_flags=(-shared '-Wl,-rpath,$ORIGIN')
        ;;
    *)
        echo "The FAISS JNI build supports macOS and Linux." >&2
        exit 1
        ;;
esac

"${CXX:-c++}" -std=c++20 -O3 -fPIC "${linker_flags[@]}" \
    -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/$jni_platform" -I"$FAISS_INCLUDE_DIR" \
    "$source_dir/src/main/cpp/native_faiss.cpp" "$FAISS_LIBRARY" "$FAISS_OPENMP_LIBRARY" \
    -Wl,-rpath,"$(dirname "$FAISS_LIBRARY")" -Wl,-rpath,"$(dirname "$FAISS_OPENMP_LIBRARY")" \
    -o "$work_dir/$library_name"

if [[ "$jni_platform" == darwin ]]; then
    for dependency in "$FAISS_LIBRARY" "$FAISS_OPENMP_LIBRARY"; do
        install_name="$(otool -D "$dependency" | sed -n '2p')"
        if [[ -n "$install_name" && "$install_name" != @rpath/* ]]; then
            install_name_tool -change "$install_name" "@rpath/$(basename "$dependency")" \
                "$work_dir/$library_name"
        fi
    done
    codesign --force --sign - "$work_dir/$library_name"
fi

mv "$work_dir/hypex-spark-matching.jar" "$work_dir/$library_name" "$output_dir/"
