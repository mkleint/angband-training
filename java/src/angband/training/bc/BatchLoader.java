package angband.training.bc;

import angband.training.TraceReader;
import angband.training.TraceReader.Record;
import angband.training.items.ItemActions;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Deque;
import java.util.Iterator;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Streams Borg traces into {@link Batch}es on a background thread.
 *
 * <p>Each of the {@code lanes} lanes reads one trace file front to back and moves on to the next
 * file from a shuffled queue when it reaches the end; the queue is reshuffled and refilled
 * forever, so the iterator never ends. The first file of each lane starts at a random record so
 * that lanes are not all in town at the same time.
 */
public final class BatchLoader implements Iterator<Batch>, AutoCloseable {

    /** Runs of more than this many decisions without game time passing are dropped. */
    public static final int DEFAULT_MAX_FROZEN_RUN = 200;

    private final List<Path> files;
    private final int lanes, steps, maxFrozenRun;
    private final Random random;
    private final Deque<Path> queue = new ArrayDeque<>();
    private final Lane[] laneState;
    private final FrozenTurnFilter.Stats filterStats = new FrozenTurnFilter.Stats();
    private final BlockingQueue<Object> ready;
    private final Thread producer;
    private volatile boolean closed;
    private volatile int epoch;
    private volatile long tooLong, records;

    public BatchLoader(List<Path> files, int lanes, int steps, long seed) {
        this(files, lanes, steps, seed, DEFAULT_MAX_FROZEN_RUN, 4);
    }

    public BatchLoader(List<Path> files, int lanes, int steps, long seed, int maxFrozenRun, int prefetch) {
        if (files.isEmpty()) throw new IllegalArgumentException("no trace files");
        this.files = List.copyOf(files);
        this.lanes = lanes;
        this.steps = steps;
        this.maxFrozenRun = maxFrozenRun;
        this.random = new Random(seed);
        this.laneState = new Lane[lanes];
        for (int i = 0; i < lanes; i++) laneState[i] = new Lane();
        this.ready = new ArrayBlockingQueue<>(prefetch);
        this.producer = new Thread(this::produce, "batch-loader");
        producer.setDaemon(true);
        producer.start();
    }

    /** All .btr / .btr.zst files under the given files or directories, sorted. */
    public static List<Path> findTraces(List<Path> roots) throws IOException {
        List<Path> out = new ArrayList<>();
        for (Path p : roots) {
            if (Files.isDirectory(p)) {
                try (Stream<Path> s = Files.walk(p)) {
                    s.filter(f -> f.toString().endsWith(".btr") || f.toString().endsWith(".btr.zst"))
                            .forEach(out::add);
                }
            } else {
                out.add(p);
            }
        }
        Collections.sort(out);
        return out;
    }

    /**
     * Deterministic train/validation split by file name, so adding files later does not move
     * existing files between the two sets.
     */
    public static List<Path> split(List<Path> files, boolean validation, int validationPercent) {
        List<Path> out = new ArrayList<>();
        for (Path f : files) {
            boolean val = Math.floorMod(f.getFileName().toString().hashCode() * 31 + 7, 100) < validationPercent;
            if (val == validation) out.add(f);
        }
        return out;
    }

    @Override
    public boolean hasNext() {
        return !closed;
    }

    @Override
    public Batch next() {
        try {
            Object o = ready.take();
            if (o instanceof RuntimeException e) throw e;
            if (o instanceof Error e) throw e;
            return (Batch) o;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(e);
        }
    }

    /** Number of times the file queue has been refilled (starts at 1). */
    public int epoch() {
        return epoch;
    }

    public long records() {
        return records;
    }

    public long tooLongActions() {
        return tooLong;
    }

    /** Frozen-turn filter counters; read while the producer runs, so approximate. */
    public String filterReport() {
        StringBuilder sb = new StringBuilder();
        sb.append(String.format("kept %,d, dropped %,d in %d frozen runs > %d; kept run lengths:",
                filterStats.kept, filterStats.dropped, filterStats.droppedRuns, maxFrozenRun));
        for (int k = 0; k < filterStats.runLengths.length; k++) {
            if (filterStats.runLengths[k] > 0) sb.append(String.format(" [%d+]:%,d", 1 << k, filterStats.runLengths[k]));
        }
        return sb.toString();
    }

    @Override
    public void close() {
        closed = true;
        producer.interrupt();
        for (Lane l : laneState) l.close();
    }

    private void produce() {
        try {
            // Assign first files and start offsets in order (deterministic for a seed), then
            // skip to the offsets in parallel since that means decompressing millions of records.
            long[] skips = new long[lanes];
            Path[] first = new Path[lanes];
            for (int i = 0; i < lanes; i++) {
                first[i] = nextFile();
                long count = recordCount(first[i]);
                skips[i] = count > 0 ? (long) (random.nextDouble() * count * 0.9) : 0;
            }
            java.util.stream.IntStream.range(0, lanes).parallel()
                    .forEach(i -> laneState[i].open(first[i], skips[i]));
            while (!closed) {
                Batch b = new Batch(lanes, steps);
                for (int lane = 0; lane < lanes; lane++) {
                    Lane l = laneState[lane];
                    for (int t = 0; t < steps; t++) {
                        fill(b, lane * steps + t, l);
                    }
                    b.laneFile[lane] = l.file == null ? null : l.file.toString();
                }
                ready.put(b);
            }
        } catch (InterruptedException e) {
            // closed
        } catch (RuntimeException | Error e) {
            if (!closed) ready.offer(e);
        }
    }

    private void fill(Batch b, int i, Lane l) {
        Record r = l.next();
        boolean reset = l.startOfFile || r.life() != l.lastLife;
        l.startOfFile = false;
        l.lastLife = r.life();
        records++;
        if (encodeStep(r, reset, b, i) < 0) tooLong++;
    }

    /**
     * Encodes one trace record into step i of the batch: observation, reset flag, sequence
     * number and the action (decoder input and target, mask). Item letters in the action become
     * item tokens ({@link ItemActions#symbolize}).
     *
     * @return the action length from {@link ActionCodec#encode}, or -1 if it was rejected
     */
    static int encodeStep(Record r, boolean reset, Batch b, int i) {
        ObservationEncoder.encode(r.snapshot(), b, i);
        b.reset[i] = reset ? 1 : 0;
        b.seq[i] = r.seq();

        int off = i * ActionCodec.MAX_LEN;
        int[] keys = ItemActions.symbolize(r.snapshot(), r.keys());
        int n = ActionCodec.encode(keys, r.queuedDirection(), b.actionOut, off);
        b.actionIn[off] = ActionCodec.BOS;
        System.arraycopy(b.actionOut, off, b.actionIn, off + 1, ActionCodec.MAX_LEN - 1);
        boolean train = n > 0 && !r.snapshot().isDead();
        b.actionMask[i] = train ? 1 : 0;
        if (!train) {
            java.util.Arrays.fill(b.actionIn, off, off + ActionCodec.MAX_LEN, ActionCodec.PAD);
            java.util.Arrays.fill(b.actionOut, off, off + ActionCodec.MAX_LEN, ActionCodec.PAD);
        }
        return n;
    }

    private Path nextFile() {
        if (queue.isEmpty()) {
            List<Path> shuffled = new ArrayList<>(files);
            Collections.shuffle(shuffled, random);
            queue.addAll(shuffled);
            epoch++;
        }
        return queue.poll();
    }

    private final class Lane {
        TraceReader reader;
        Iterator<Record> it;
        Path file;
        long lastLife = -1;
        boolean startOfFile;

        Record next() {
            for (int attempts = 0; ; attempts++) {
                if (it == null) open(nextFile(), 0);
                if (it.hasNext()) return it.next();
                close();
                if (attempts > files.size() + 1) throw new IllegalStateException("all trace files are empty");
            }
        }

        /** Opens a file, skipping its first {@code skip} records without filtering them. */
        void open(Path f, long skip) {
            file = f;
            try {
                reader = new TraceReader(file);
                for (long s = 0; s < skip && reader.next() != null; s++) {
                    // skip
                }
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            it = new FrozenTurnFilter(reader.iterator(), maxFrozenRun, filterStats);
            startOfFile = true;
        }

        void close() {
            if (reader != null) {
                try {
                    reader.close();
                } catch (IOException e) {
                    // ignore
                }
            }
            reader = null;
            it = null;
        }
    }

    private static final Pattern DECISIONS = Pattern.compile("decisions=(\\d+)");

    /** Approximate record count from the collector's .progress file, or 0 if unknown. */
    static long recordCount(Path trace) {
        Path p = trace.resolveSibling(trace.getFileName() + ".progress");
        try {
            if (!Files.exists(p)) return 0;
            Matcher m = DECISIONS.matcher(Files.readString(p));
            long last = 0;
            while (m.find()) last = Long.parseLong(m.group(1));
            return last;
        } catch (IOException | NumberFormatException e) {
            return 0;
        }
    }
}
