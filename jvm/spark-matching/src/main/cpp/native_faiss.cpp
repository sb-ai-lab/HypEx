#include <jni.h>

#include <algorithm>
#include <exception>
#include <vector>

#include <faiss/IndexFlat.h>

extern "C" int omp_get_max_threads();
extern "C" void omp_set_num_threads(int);

namespace {

struct FlatIndex {
    FlatIndex(int dimension, int threads) : index(dimension), threads(threads) {}

    faiss::IndexFlatL2 index;
    int threads;
};

class SearchThreads {
public:
    explicit SearchThreads(int threads) : previous_(omp_get_max_threads()) {
        omp_set_num_threads(threads);
    }

    ~SearchThreads() {
        omp_set_num_threads(previous_);
    }

private:
    int previous_;
};

class FloatElements {
public:
    FloatElements(JNIEnv* env, jfloatArray array, jint mode)
        : env_(env), array_(array), mode_(mode), data(env->GetFloatArrayElements(array, nullptr)) {}

    ~FloatElements() {
        if (data != nullptr) {
            env_->ReleaseFloatArrayElements(array_, data, mode_);
        }
    }

private:
    JNIEnv* env_;
    jfloatArray array_;
    jint mode_;

public:
    jfloat* const data;
};

void report(JNIEnv* env, const std::exception& error) {
    jclass errorClass = env->FindClass("java/lang/IllegalStateException");
    if (errorClass != nullptr) {
        env->ThrowNew(errorClass, error.what());
    }
}

} // namespace

extern "C" JNIEXPORT jlong JNICALL Java_hypex_matching_NativeFaiss_open(
    JNIEnv* env, jclass, jint dimension, jint threads
) {
    try {
        return reinterpret_cast<jlong>(new FlatIndex(dimension, threads));
    } catch (const std::exception& error) {
        report(env, error);
        return 0;
    }
}

extern "C" JNIEXPORT void JNICALL Java_hypex_matching_NativeFaiss_add(
    JNIEnv* env, jclass, jlong handle, jint count, jfloatArray vectors
) {
    try {
        FloatElements input(env, vectors, JNI_ABORT);
        if (input.data != nullptr) {
            reinterpret_cast<FlatIndex*>(handle)->index.add(count, input.data);
        }
    } catch (const std::exception& error) {
        report(env, error);
    }
}

extern "C" JNIEXPORT void JNICALL Java_hypex_matching_NativeFaiss_search(
    JNIEnv* env, jclass, jlong handle, jint count, jfloatArray queries, jint k,
    jfloatArray distances, jlongArray labels
) {
    try {
        FloatElements input(env, queries, JNI_ABORT);
        if (input.data == nullptr) {
            return;
        }
        FloatElements output(env, distances, 0);
        if (output.data == nullptr) {
            return;
        }
        const auto size = static_cast<std::size_t>(env->GetArrayLength(labels));
        std::vector<faiss::idx_t> nativeLabels(size);
        auto* index = reinterpret_cast<FlatIndex*>(handle);
        SearchThreads threads(index->threads);
        index->index.search(count, input.data, k, output.data, nativeLabels.data());

        std::vector<jlong> javaLabels(nativeLabels.begin(), nativeLabels.end());
        env->SetLongArrayRegion(labels, 0, static_cast<jsize>(size), javaLabels.data());
    } catch (const std::exception& error) {
        report(env, error);
    }
}

extern "C" JNIEXPORT void JNICALL Java_hypex_matching_NativeFaiss_close(
    JNIEnv*, jclass, jlong handle
) {
    delete reinterpret_cast<FlatIndex*>(handle);
}
