package angband.training.rl;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/**
 * Compact binary sidecar ({@code <trace>.rlw}) aligned to a v3 {@code .btr} / {@code .btr.zst}
 * self-play trace by record {@code seq}.
 *
 * <p>Layout (little-endian):
 * <ul>
 *   <li>Header (16 bytes): {@code "RLW1"} (4), version {@code 1} (4), record bytes {@code 16} (4),
 *       flags {@code 0} (4).</li>
 *   <li>Records (16 bytes each, strictly increasing {@code seq}):
 *       {@code int64 seq}, {@code float32 restWeight}, {@code float32 mcReturn}.</li>
 * </ul>
 *
 * <p>{@code restWeight == 0f} masks a step from ReST policy imitation (e.g. fatal floor visit or
 * invalid/frozen action), while a finite {@code mcReturn} still trains the AWR critic {@code V(s)}
 * on that step. {@code Float.isNaN(mcReturn)} marks steps excluded from critic training.
 */
public final class RlSidecar {

    private static final String MAGIC = "RLW1";
    private static final int VERSION = 1;
    private static final int RECORD_BYTES = 16;

    private RlSidecar() {
    }

    /** Returns the sibling {@code .rlw} sidecar path for a trace file. */
    public static Path forTrace(Path tracePath) {
        return tracePath.resolveSibling(tracePath.getFileName() + ".rlw");
    }

    /** Sequential binary writer for {@code .rlw} sidecars. */
    public static final class Writer implements AutoCloseable {
        private final Path path;
        private final OutputStream out;
        private final byte[] recBuf = new byte[RECORD_BYTES];
        private final ByteBuffer recBB = ByteBuffer.wrap(recBuf).order(ByteOrder.LITTLE_ENDIAN);
        private long count;
        private long lastSeq = -1;
        private boolean closed;

        public Writer(Path path) throws IOException {
            this.path = path;
            Path parent = path.toAbsolutePath().getParent();
            if (parent != null) Files.createDirectories(parent);
            this.out = new BufferedOutputStream(Files.newOutputStream(path), 1 << 16);
            ByteBuffer h = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
            h.put(MAGIC.getBytes(StandardCharsets.US_ASCII));
            h.putInt(VERSION);
            h.putInt(RECORD_BYTES);
            h.putInt(0);
            out.write(h.array());
        }

        public synchronized void write(long seq, float restWeight, float mcReturn) throws IOException {
            if (closed) throw new IOException("RlSidecar.Writer already closed: " + path);
            if (seq <= lastSeq) {
                throw new IllegalArgumentException("non-monotonic seq " + seq + " after " + lastSeq);
            }
            recBB.clear();
            recBB.putLong(seq);
            recBB.putFloat(restWeight);
            recBB.putFloat(mcReturn);
            out.write(recBuf);
            lastSeq = seq;
            count++;
        }

        public synchronized void flush() throws IOException {
            if (!closed) out.flush();
        }

        public synchronized long count() {
            return count;
        }

        public Path path() {
            return path;
        }

        @Override
        public synchronized void close() throws IOException {
            if (closed) return;
            closed = true;
            out.flush();
            out.close();
        }
    }

    /**
     * In-memory table of {@code (seq, restWeight, mcReturn)} for one trace file. Supports fast
     * O(1) sequential cursor lookup with binary-search fallback, immune to filter drops and skips.
     */
    public static final class Table {
        private final long[] seqs;
        private final float[] weights;
        private final float[] returns;
        private int cursor;

        private Table(long[] seqs, float[] weights, float[] returns) {
            this.seqs = seqs;
            this.weights = weights;
            this.returns = returns;
        }

        public static Table load(Path path) throws IOException {
            long fileBytes = Files.size(path);
            int est = fileBytes > 16 ? (int) Math.min(Integer.MAX_VALUE / 4, (fileBytes - 16) / RECORD_BYTES) : 16;
            long[] seqs = new long[Math.max(16, est)];
            float[] weights = new float[seqs.length];
            float[] returns = new float[seqs.length];
            int n = 0;

            try (DataInputStream in = new DataInputStream(new BufferedInputStream(Files.newInputStream(path), 1 << 16))) {
                byte[] h = new byte[16];
                in.readFully(h);
                ByteBuffer hb = ByteBuffer.wrap(h).order(ByteOrder.LITTLE_ENDIAN);
                byte[] magic = new byte[4];
                hb.get(magic);
                if (!MAGIC.equals(new String(magic, StandardCharsets.US_ASCII))) {
                    throw new IOException(path + ": not an RLW1 sidecar");
                }
                int ver = hb.getInt();
                int recBytes = hb.getInt();
                if (ver != VERSION || recBytes != RECORD_BYTES) {
                    throw new IOException(path + ": unsupported RLW version " + ver + " (" + recBytes + " bytes)");
                }
                byte[] rb = new byte[RECORD_BYTES];
                ByteBuffer rbb = ByteBuffer.wrap(rb).order(ByteOrder.LITTLE_ENDIAN);
                while (true) {
                    try {
                        in.readFully(rb);
                    } catch (EOFException e) {
                        break;
                    }
                    if (n == seqs.length) {
                        int grown = seqs.length * 2;
                        seqs = Arrays.copyOf(seqs, grown);
                        weights = Arrays.copyOf(weights, grown);
                        returns = Arrays.copyOf(returns, grown);
                    }
                    seqs[n] = rbb.getLong(0);
                    weights[n] = rbb.getFloat(8);
                    returns[n] = rbb.getFloat(12);
                    n++;
                }
            }
            if (n != seqs.length) {
                seqs = Arrays.copyOf(seqs, n);
                weights = Arrays.copyOf(weights, n);
                returns = Arrays.copyOf(returns, n);
            }
            return new Table(seqs, weights, returns);
        }

        public int size() {
            return seqs.length;
        }

        /** Finds the index for {@code seq}, or {@code -1} if absent. Optimized for monotonic scans. */
        public int findIndex(long seq) {
            int n = seqs.length;
            if (n == 0) return -1;
            int c = cursor;
            if (c < n) {
                if (seqs[c] == seq) {
                    cursor = c + 1;
                    return c;
                }
                if (seqs[c] < seq) {
                    int limit = Math.min(n, c + 16);
                    for (int i = c + 1; i < limit; i++) {
                        if (seqs[i] == seq) {
                            cursor = i + 1;
                            return i;
                        }
                        if (seqs[i] > seq) {
                            cursor = i;
                            return -1;
                        }
                    }
                }
            }
            int idx = Arrays.binarySearch(seqs, seq);
            if (idx >= 0) {
                cursor = idx + 1;
                return idx;
            }
            cursor = Math.min(n, -(idx + 1));
            return -1;
        }

        public float restWeight(int idx) {
            return weights[idx];
        }

        public float mcReturn(int idx) {
            return returns[idx];
        }
    }
}
