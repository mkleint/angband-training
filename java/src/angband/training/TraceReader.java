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

    /** One Borg decision: what the screen showed and the keys the Borg queued. */
    public record Record(long seq, long life, Snapshot snapshot, int[] keys, int queuedDirection) {
        public int firstKey() {
            return keys.length > 0 ? keys[0] : 0;
        }
    }

    private static final int VERSION = 2;

    private final Path path;
    private final Process zstd;
    private final DataInputStream in;
    private final byte[] fixed = new byte[8 + Snapshot.BYTES + 8];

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
                    + " (v1 traces have no inventory/equipment/monster panels; collect them again)");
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
        b.getShort();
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
        return new Record(seq, life, snap, keys, qdir);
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
