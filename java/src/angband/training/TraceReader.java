package angband.training;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Iterator;
import java.util.NoSuchElementException;

/**
 * Reads Borg trace files written by angband/src/borg/borg-trace.c.
 * Files ending in ".zst" are decompressed through the zstd command.
 */
public final class TraceReader implements Iterable<TraceReader.Record>, AutoCloseable {

    /** Bit 15 of the 16-bit reserved slot marks a valid packed panel offset. */
    public static final int PANEL_VALID_BIT = 0x8000;

    /**
     * Packs Angband's {@code (Term->offset_x, Term->offset_y)} into the 16-bit BTRC v3 reserved
     * slot: bit 15 = valid, bits 8..14 = {@code offsetY} (0..127), bits 0..7 = {@code offsetX} (0..255).
     * Returns {@code 0} (invalid) if either coordinate is out of range.
     */
    public static int packPanelOffset(int offsetX, int offsetY) {
        if (offsetX < 0 || offsetX > 255 || offsetY < 0 || offsetY > 127) {
            return 0;
        }
        return PANEL_VALID_BIT | ((offsetY & 0x7F) << 8) | (offsetX & 0xFF);
    }

    public static boolean hasPanelOffset(int packed) {
        return (packed & PANEL_VALID_BIT) != 0;
    }

    public static int panelOffsetX(int packed) {
        return hasPanelOffset(packed) ? (packed & 0xFF) : -1;
    }

    public static int panelOffsetY(int packed) {
        return hasPanelOffset(packed) ? ((packed >>> 8) & 0x7F) : -1;
    }

    /** One Borg decision: what the screen showed and the keys the Borg queued. */
    public record Record(long seq, long life, Snapshot snapshot, int[] keys, int queuedDirection,
            int packedPanelOffset) {

        /** Backwards-compatible 5-arg constructor defaulting {@code packedPanelOffset} to 0 (unpacked/legacy). */
        public Record(long seq, long life, Snapshot snapshot, int[] keys, int queuedDirection) {
            this(seq, life, snapshot, keys, queuedDirection, 0);
        }

        public int firstKey() {
            return keys.length > 0 ? keys[0] : 0;
        }

        public boolean hasPanelOffset() {
            return TraceReader.hasPanelOffset(packedPanelOffset);
        }

        public int panelOffsetX() {
            return TraceReader.panelOffsetX(packedPanelOffset);
        }

        public int panelOffsetY() {
            return TraceReader.panelOffsetY(packedPanelOffset);
        }
    }

    private static final int VERSION = 3;

    private final Path path;
    private final Process zstd;
    private final DataInputStream in;
    private final byte[] fixed = new byte[8 + Snapshot.BYTES + 8];
    private long recordsRead;

    public TraceReader(Path path) throws IOException {
        this.path = path;
        InputStream raw;
        if (path.toString().endsWith(".zst")) {
            zstd = new ProcessBuilder("/opt/homebrew/bin/zstd", "-dc", "-q", path.toString())
                    .redirectError(ProcessBuilder.Redirect.INHERIT).start();
            raw = zstd.getInputStream();
        } else {
            zstd = null;
            raw = Files.newInputStream(path);
        }
        in = new DataInputStream(new BufferedInputStream(raw, 1 << 20));
        readHeader();
    }

    private void readHeader() throws IOException {
        byte[] h = new byte[28];
        in.readFully(h);
        ByteBuffer b = ByteBuffer.wrap(h).order(ByteOrder.LITTLE_ENDIAN);
        byte[] magic = new byte[4];
        b.get(magic);
        if (!"BTRC".equals(new String(magic, java.nio.charset.StandardCharsets.US_ASCII))) {
            throw new IOException(path + ": not a Borg trace");
        }
        int version = b.getInt();
        if (version != VERSION) {
            throw new IOException(path + ": trace format v" + version + ", expected v" + VERSION
                    + " (v1 traces have no panels, v2 no spells panel; collect them again)");
        }
        int snapBytes = b.getInt(), rows = b.getInt(), cols = b.getInt(), nstats = b.getInt(), npanels = b.getInt();
        if (snapBytes != Snapshot.BYTES || rows != Snapshot.ROWS || cols != Snapshot.COLS
                || nstats != Snapshot.NSTATS || npanels != Snapshot.PANELS) {
            throw new IOException(path + ": unsupported trace layout v" + version + " " + snapBytes + " bytes");
        }
    }

    /** Returns the next record, or null at the end (a truncated last record is ignored). */
    public Record next() throws IOException {
        try {
            in.readFully(fixed);
        } catch (EOFException e) {
            return null;
        }
        ByteBuffer b = ByteBuffer.wrap(fixed).order(ByteOrder.LITTLE_ENDIAN);
        long seq = Integer.toUnsignedLong(b.getInt());
        long life = Integer.toUnsignedLong(b.getInt());
        Snapshot snap = Snapshot.read(b);
        b.order(ByteOrder.LITTLE_ENDIAN);
        int nkeys = Short.toUnsignedInt(b.getShort());
        int packedPanel = Short.toUnsignedInt(b.getShort());
        int qdir = b.getInt();
        byte[] kb = new byte[nkeys * 4];
        try {
            in.readFully(kb);
        } catch (EOFException e) {
            return null;
        }
        ByteBuffer k = ByteBuffer.wrap(kb).order(ByteOrder.LITTLE_ENDIAN);
        int[] keys = new int[nkeys];
        for (int i = 0; i < nkeys; i++) keys[i] = k.getInt();
        recordsRead++;
        return new Record(seq, life, snap, keys, qdir, packedPanel);
    }

    /** Number of raw trace records consumed so far (via {@link #next}, {@link #nextHeader}, or {@link #skipRecords}). */
    public long recordsRead() {
        return recordsRead;
    }

    /**
     * Reads only the record header (seq, life, 16 stats) without allocating a {@link Snapshot} or
     * key array, advancing past the full record. Writes {@code [seq, life]} into {@code seqLife}
     * and the 16 stats into {@code statsOut}. Returns false at EOF (or truncated trailing record).
     */
    public boolean nextHeader(long[] seqLife, int[] statsOut) throws IOException {
        try {
            in.readFully(fixed);
        } catch (EOFException e) {
            return false;
        }
        ByteBuffer b = ByteBuffer.wrap(fixed).order(ByteOrder.LITTLE_ENDIAN);
        seqLife[0] = Integer.toUnsignedLong(b.getInt(0));
        seqLife[1] = Integer.toUnsignedLong(b.getInt(4));
        for (int i = 0; i < Snapshot.NSTATS; i++) {
            statsOut[i] = b.getInt(8 + i * 4);
        }
        int nkeys = Short.toUnsignedInt(b.getShort(8 + Snapshot.BYTES));
        try {
            if (nkeys > 0) in.skipNBytes((long) nkeys * 4);
        } catch (EOFException e) {
            return false;
        }
        recordsRead++;
        return true;
    }

    /**
     * Skips up to {@code count} raw records without allocating {@link Snapshot}s.
     *
     * @return the number of complete records skipped
     */
    public long skipRecords(long count) throws IOException {
        long skipped = 0;
        ByteBuffer b = ByteBuffer.wrap(fixed).order(ByteOrder.LITTLE_ENDIAN);
        while (skipped < count) {
            try {
                in.readFully(fixed);
                int nkeys = Short.toUnsignedInt(b.getShort(8 + Snapshot.BYTES));
                if (nkeys > 0) in.skipNBytes((long) nkeys * 4);
            } catch (EOFException e) {
                break;
            }
            recordsRead++;
            skipped++;
        }
        return skipped;
    }

    @Override
    public Iterator<Record> iterator() {
        return new Iterator<>() {
            private Record pending;
            private boolean done;

            @Override
            public boolean hasNext() {
                if (pending == null && !done) {
                    try {
                        pending = TraceReader.this.next();
                    } catch (IOException e) {
                        throw new java.io.UncheckedIOException(e);
                    }
                    done = pending == null;
                }
                return pending != null;
            }

            @Override
            public Record next() {
                if (!hasNext()) throw new NoSuchElementException();
                Record r = pending;
                pending = null;
                return r;
            }
        };
    }

    @Override
    public void close() throws IOException {
        // Stop zstd first; closing the pipe while it is still writing makes it report errors.
        if (zstd != null) {
            zstd.destroy();
            try {
                zstd.waitFor(2, java.util.concurrent.TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        in.close();
    }
}
