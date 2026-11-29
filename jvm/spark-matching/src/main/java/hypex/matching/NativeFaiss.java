package hypex.matching;

final class NativeFaiss {
    static {
        System.loadLibrary("hypex_faiss");
    }

    static native long open(int dimension, int threads);
    static native void add(long handle, int count, float[] vectors);
    static native void search(
        long handle, int count, float[] queries, int k, float[] distances, long[] labels
    );
    static native void close(long handle);

    private NativeFaiss() {}
}
