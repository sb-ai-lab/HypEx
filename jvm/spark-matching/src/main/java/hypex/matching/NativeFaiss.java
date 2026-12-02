package hypex.matching;

import org.apache.spark.SparkEnv;
import org.apache.spark.SparkFiles;

final class NativeFaiss {
    static {
        SparkEnv env = SparkEnv.get();
        String archiveLibrary = env == null ? "" :
            env.conf().get("spark.hypex.nativeArchiveLibrary", "");
        if (archiveLibrary.isEmpty()) {
            System.loadLibrary("hypex_faiss");
        } else {
            System.load(SparkFiles.get(archiveLibrary));
        }
    }

    static native long open(int dimension, int threads);
    static native void add(long handle, int count, float[] vectors);
    static native void search(
        long handle, int count, float[] queries, int k, float[] distances, long[] labels
    );
    static native void close(long handle);

    private NativeFaiss() {}
}
