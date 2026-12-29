package angband.training;

import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.TimeUnit;

/**
 * Writes v3 Borg trace files (.btr or .btr.zst) matching angband/src/borg/borg-trace.c
 * so DAgger rollouts are 100% binary-compatible with {@link TraceReader}, {@link angband.training.bc.BatchLoader},
 * and all existing trace tooling.
 */
public final class TraceWriter implements AutoCloseable {

    private static final int VERSION = 3;
    private static final int PROGRESS_EVERY = 2000;
    private static final int FIXED_BYTES = 8 + Snapshot.BYTES + 8;

    private final Path path;
    private final Path progressPath;
    private final Process zstd;
    private final OutputStream out;
    private final byte[] fixedBuf = new byte[FIXED_BYTES];
    private final ByteBuffer fixedBB = ByteBuffer.wrap(fixedBuf).order(ByteOrder.LITTLE_ENDIAN);
    private byte[] keyBuf = new byte[64 * 4];
    private ByteBuffer keyBB = ByteBuffer.wrap(keyBuf).order(ByteOrder.LITTLE_ENDIAN);

    private long seq;
    private long count;
    private long lastLife;
    private int lastDepth, lastMaxDepth, lastLev;
    private boolean closed;

    public TraceWriter(Path path) throws IOException {
        this.path = path;
        this.progressPath = path.resolveSibling(path.getFileName() + ".progress");
        Path parent = path.toAbsolutePath().getParent();
        if (parent != null) Files.createDirectories(parent);
        if (path.toString().endsWith(".zst")) {
            String zstdBin = Files.isExecutable(Path.of("/opt/homebrew/bin/zstd"))
                    ? "/opt/homebrew/bin/zstd" : "zstd";
            this.zstd = new ProcessBuilder(zstdBin, "-q", "-3", "-c")
                    .redirectOutput(path.toFile())
                    .redirectError(ProcessBuilder.Redirect.INHERIT)
                    .start();
            this.out = new BufferedOutputStream(zstd.getOutputStream(), 1 << 20);
        } else {
            this.zstd = null;
            this.out = new BufferedOutputStream(Files.newOutputStream(path), 1 << 20);
        }
        writeHeader();
    }

    private void writeHeader() throws IOException {
        ByteBuffer h = ByteBuffer.allocate(28).order(ByteOrder.LITTLE_ENDIAN);
        h.put("BTRC".getBytes(StandardCharsets.US_ASCII));
        h.putInt(VERSION);
        h.putInt(Snapshot.BYTES);
        h.putInt(Snapshot.ROWS);
        h.putInt(Snapshot.COLS);
        h.putInt(Snapshot.NSTATS);
        h.putInt(Snapshot.PANELS);
        out.write(h.array());
    }

    /** Appends one labeled decision record and updates the .progress sidecar periodically. */
    public synchronized void write(long life, Snapshot snap, int[] keys, int queuedDirection) throws IOException {
        write(life, snap, keys, queuedDirection, 0);
    }

    /**
     * Appends one labeled decision record with an optional packed 16-bit panel offset
     * (see {@link TraceReader#packPanelOffset(int, int)}; pass {@code 0} when unavailable).
     */
    public synchronized void write(long life, Snapshot snap, int[] keys, int queuedDirection,
            int packedPanelOffset) throws IOException {
        if (closed) throw new IOException("TraceWriter already closed: " + path);
        if (keys == null || keys.length == 0) return;
        writeRecord(life, snap, keys, queuedDirection, packedPanelOffset);
    }

    /**
     * Appends one context-only observation record ({@code nkeys = 0, qdir = 0}) used to warm up
     * the LSTM hidden state and temporal deltas before a DAgger burst without contributing to the
     * action loss ({@link angband.training.bc.BatchLoader} sets {@code actionMask = 0}).
     */
    public synchronized void writeContext(long life, Snapshot snap) throws IOException {
        writeContext(life, snap, 0);
    }

    /** Appends one context-only observation record with an optional packed 16-bit panel offset. */
    public synchronized void writeContext(long life, Snapshot snap, int packedPanelOffset) throws IOException {
        if (closed) throw new IOException("TraceWriter already closed: " + path);
        writeRecord(life, snap, EMPTY_KEYS, 0, packedPanelOffset);
    }

    private static final int[] EMPTY_KEYS = new int[0];

    private void writeRecord(long life, Snapshot snap, int[] keys, int queuedDirection,
            int packedPanelOffset) throws IOException {
        fixedBB.clear();
        fixedBB.putInt((int) seq);
        fixedBB.putInt((int) life);
        snap.write(fixedBB);
        fixedBB.order(ByteOrder.LITTLE_ENDIAN);
        fixedBB.putShort((short) keys.length);
        fixedBB.putShort((short) (packedPanelOffset & 0xFFFF));
        fixedBB.putInt(queuedDirection);
        out.write(fixedBuf);

        int keyBytes = keys.length * 4;
        if (keyBytes > 0) {
            if (keyBytes > keyBuf.length) {
                keyBuf = new byte[keyBytes];
                keyBB = ByteBuffer.wrap(keyBuf).order(ByteOrder.LITTLE_ENDIAN);
            }
            keyBB.clear();
            for (int k : keys) keyBB.putInt(k);
            out.write(keyBuf, 0, keyBytes);
        }

        seq++;
        count++;
        lastLife = life;
        lastDepth = snap.stat(Snapshot.DEPTH);
        lastMaxDepth = snap.stat(Snapshot.MAX_DEPTH);
        lastLev = snap.stat(Snapshot.LEV);
        if (count % PROGRESS_EVERY == 0) {
            writeProgress();
        }
    }

    /**
     * Advances the record sequence counter without writing a record, creating an explicit
     * sequence gap (e.g. between disjoint DAgger expert-takeover bursts) so
     * {@link angband.training.bc.BatchLoader} resets LSTM state at the burst boundary.
     */
    public synchronized void advanceSeq(long delta) {
        if (delta > 0 && count > 0) {
            seq += delta;
        }
    }

    public synchronized long recordsWritten() {
        return count;
    }

    public Path path() {
        return path;
    }

    private void writeProgress() {
        String line = String.format("time=%d decisions=%d life=%d depth=%d max_depth=%d clvl=%d%n",
                System.currentTimeMillis() / 1000L, count, lastLife, lastDepth, lastMaxDepth, lastLev);
        try {
            Files.writeString(progressPath, line, StandardCharsets.US_ASCII);
        } catch (IOException ignored) {
            // best effort
        }
    }

    @Override
    public synchronized void close() throws IOException {
        if (closed) return;
        closed = true;
        try {
            out.flush();
            out.close();
            if (zstd != null) {
                if (!zstd.waitFor(30, TimeUnit.SECONDS)) {
                    zstd.destroyForcibly();
                    throw new IOException("zstd timed out finishing " + path);
                }
                if (zstd.exitValue() != 0) {
                    throw new IOException("zstd exited with " + zstd.exitValue() + " for " + path);
                }
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            if (zstd != null) zstd.destroyForcibly();
            throw new IOException("interrupted closing " + path, e);
        } finally {
            if (count > 0) writeProgress();
        }
    }
}
