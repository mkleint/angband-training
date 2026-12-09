package angband.training.bc;

import angband.training.Snapshot;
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
    /** Default number of decisions before a death to trim out of training data. */
    public static final int DEFAULT_DEATH_TAIL = 50;
    /** Default loss weight for non-movement / multi-key decisions (1.0 = unweighted true Borg probs). */
    public static final float DEFAULT_NON_MOVE_WEIGHT = 1.0f;
    /** Default additional multiplier when the character is in danger (1.0 = unweighted). */
    public static final float DEFAULT_DANGER_MULT = 1.0f;
    /** Default fraction of lanes dedicated to early-game (clvl <= DEFAULT_EARLY_MAX_LEV) lives. */
    public static final float DEFAULT_EARLY_FRAC = 0.25f;
    /** Default maximum character level emitted by early-game lanes. */
    public static final int DEFAULT_EARLY_MAX_LEV = 8;
    /** After this many consecutive records above earlyMaxLev, an early lane moves to the next file. */
    private static final int EARLY_SKIP_BAILOUT = 15_000;
    /** Sequence jump larger than this (from dropped frozen/loop runs) resets the LSTM state. */
    private static final long SEQ_RESET_GAP = 20;

    private final List<Path> files;
    private final int lanes, steps, maxFrozenRun, deathTail, earlyLanes, earlyMaxLev;
    private final boolean filterLoops;
    private final float nonMoveWeight, dangerMult;
    private final Random random;
    private final Deque<Path> queue = new ArrayDeque<>();
    private final Deque<Path> earlyQueue = new ArrayDeque<>();
    private final Lane[] laneState;
    private final FrozenTurnFilter.Stats filterStats = new FrozenTurnFilter.Stats();
    private final BorgLoopFilter.Stats loopStats = new BorgLoopFilter.Stats();
    private final DeathTailFilter.Stats deathStats = new DeathTailFilter.Stats();
    private final BlockingQueue<Object> ready;
    private final Thread producer;
    private volatile boolean closed;
    private volatile int epoch;
    private volatile long tooLong, records, earlyRecords;

    public BatchLoader(List<Path> files, int lanes, int steps, long seed) {
        this(files, lanes, steps, seed, DEFAULT_MAX_FROZEN_RUN, DEFAULT_DEATH_TAIL,
                DEFAULT_NON_MOVE_WEIGHT, DEFAULT_DANGER_MULT, true, 0.0f, DEFAULT_EARLY_MAX_LEV, 4);
    }

    public BatchLoader(List<Path> files, int lanes, int steps, long seed,
            int maxFrozenRun, int deathTail, float nonMoveWeight, float dangerMult, int prefetch) {
        this(files, lanes, steps, seed, maxFrozenRun, deathTail, nonMoveWeight, dangerMult,
                true, 0.0f, DEFAULT_EARLY_MAX_LEV, prefetch);
    }

    public BatchLoader(List<Path> files, int lanes, int steps, long seed,
            int maxFrozenRun, int deathTail, float nonMoveWeight, float dangerMult,
            boolean filterLoops, float earlyFrac, int earlyMaxLev, int prefetch) {
        if (files.isEmpty()) throw new IllegalArgumentException("no trace files");
        this.files = List.copyOf(files);
        this.lanes = lanes;
        this.steps = steps;
        this.maxFrozenRun = maxFrozenRun;
        this.deathTail = Math.max(0, deathTail);
        this.nonMoveWeight = nonMoveWeight;
        this.dangerMult = dangerMult;
        this.filterLoops = filterLoops;
        int el = Math.round(lanes * Math.max(0f, Math.min(1f, earlyFrac)));
        if (earlyFrac > 0f && earlyFrac < 1f && lanes > 1) el = Math.max(1, Math.min(lanes - 1, el));
        this.earlyLanes = el;
        this.earlyMaxLev = Math.max(1, earlyMaxLev);
        this.random = new Random(seed);
        this.laneState = new Lane[lanes];
        for (int i = 0; i < lanes; i++) laneState[i] = new Lane(i < earlyLanes);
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

    public int earlyLanes() {
        return earlyLanes;
    }

    /** Frozen-turn, Borg-loop and death-tail filter counters; read while the producer runs, so approximate. */
    public String filterReport() {
        StringBuilder sb = new StringBuilder();
        sb.append(String.format("frozen: kept %,d, dropped %,d in %d runs > %d; ",
                filterStats.kept, filterStats.dropped, filterStats.droppedRuns, maxFrozenRun));
        if (filterLoops) {
            sb.append(String.format("loops: dropped rest %,d (%d loops), tunnel %,d (%d loops), repeat %,d; ",
                    loopStats.droppedRest, loopStats.restLoops,
                    loopStats.droppedTunnel, loopStats.tunnelLoops,
                    loopStats.droppedRepeat));
        }
        sb.append(String.format("death-tail: dropped %,d (%d deaths)",
                deathStats.droppedRecords, deathStats.deathsSeen));
        if (earlyLanes > 0) {
            sb.append(String.format("; early-lanes: %d/%d (clvl<=%d: %,d / %,d = %.1f%%)",
                    earlyLanes, lanes, earlyMaxLev, earlyRecords, records,
                    100.0 * earlyRecords / Math.max(1, records)));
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
            long[] skips = new long[lanes];
            Path[] first = new Path[lanes];
            for (int i = 0; i < lanes; i++) {
                if (laneState[i].earlyOnly) {
                    first[i] = nextEarlyFile();
                    skips[i] = 0; // start at record 0 (clvl 1) so early-game lives aren't skipped
                } else {
                    first[i] = nextFile();
                    long count = recordCount(first[i]);
                    skips[i] = count > 0 ? (long) (random.nextDouble() * count * 0.9) : 0;
                }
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
        boolean seqGap = !l.startOfFile && l.lastSeq >= 0 && Math.abs(r.seq() - l.lastSeq) > SEQ_RESET_GAP;
        boolean reset = l.startOfFile || r.life() != l.lastLife || seqGap;
        if (reset) l.stepState.reset();
        l.startOfFile = false;
        l.lastLife = r.life();
        l.lastSeq = r.seq();
        records++;
        if (r.snapshot().stat(Snapshot.LEV) <= earlyMaxLev) earlyRecords++;
        int[] symKeys = ItemActions.symbolize(r.snapshot(), r.keys());
        if (encodeStep(r, symKeys, l.stepState, reset, nonMoveWeight, dangerMult, b, i) < 0) tooLong++;
        l.stepState.update(r.snapshot());
    }

    /** Convenience overload for single-step encoding without temporal state (e.g. BcExamples). */
    static int encodeStep(Record r, boolean reset, Batch b, int i) {
        int[] symKeys = ItemActions.symbolize(r.snapshot(), r.keys());
        return encodeStep(r, symKeys, null, reset, DEFAULT_NON_MOVE_WEIGHT, DEFAULT_DANGER_MULT, b, i);
    }

    /**
     * Encodes one trace record into step {@code i} of the batch: observation, reset flag, sequence
     * number, action (decoder input and target, mask, importance weight).
     *
     * @return the action length from {@link ActionCodec#encode}, or -1 if it was rejected
     */
    static int encodeStep(Record r, int[] symKeys, ObservationEncoder.StepState prev, boolean reset,
            float nonMoveWeight, float dangerMult, Batch b, int i) {
        boolean danger = ObservationEncoder.encode(r.snapshot(), prev, reset, b, i);
        b.reset[i] = reset ? 1 : 0;
        b.seq[i] = r.seq();

        int off = i * ActionCodec.MAX_LEN;
        int n = ActionCodec.encode(symKeys, r.queuedDirection(), b.actionOut, off);
        b.actionIn[off] = ActionCodec.BOS;
        System.arraycopy(b.actionOut, off, b.actionIn, off + 1, ActionCodec.MAX_LEN - 1);
        boolean train = n > 0 && !r.snapshot().isDead();
        b.actionMask[i] = train ? 1 : 0;
        if (train) {
            float w = isBasicMove(symKeys, r.queuedDirection()) ? 1.0f : nonMoveWeight;
            if (danger) w *= dangerMult;
            b.actionWeight[i] = w;
        } else {
            b.actionWeight[i] = 0f;
            java.util.Arrays.fill(b.actionIn, off, off + ActionCodec.MAX_LEN, ActionCodec.PAD);
            java.util.Arrays.fill(b.actionOut, off, off + ActionCodec.MAX_LEN, ActionCodec.PAD);
        }
        return n;
    }

    /** True for single-key movement/wait actions ('1'..'9', '.', ',') with no queued direction. */
    static boolean isBasicMove(int[] keys, int queuedDirection) {
        if (queuedDirection != 0 || keys.length != 1) return false;
        int k = keys[0];
        return (k >= '1' && k <= '9') || k == '.' || k == ',';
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

    private Path nextEarlyFile() {
        if (earlyQueue.isEmpty()) {
            List<Path> shuffled = new ArrayList<>(files);
            Collections.shuffle(shuffled, random);
            earlyQueue.addAll(shuffled);
        }
        return earlyQueue.poll();
    }

    private final class Lane {
        final boolean earlyOnly;
        TraceReader reader;
        Iterator<Record> it;
        Path file;
        long lastLife = -1;
        long lastSeq = -1;
        boolean startOfFile;
        int deepSkipped;
        final ObservationEncoder.StepState stepState = new ObservationEncoder.StepState();

        Lane(boolean earlyOnly) {
            this.earlyOnly = earlyOnly;
        }

        Record next() {
            for (int attempts = 0; ; ) {
                if (it == null) {
                    open(earlyOnly ? nextEarlyFile() : nextFile(), 0);
                    attempts++;
                }
                while (it.hasNext()) {
                    Record r = it.next();
                    if (!earlyOnly) return r;
                    if (r.snapshot().stat(Snapshot.LEV) <= earlyMaxLev) {
                        deepSkipped = 0;
                        return r;
                    }
                    if (++deepSkipped >= EARLY_SKIP_BAILOUT) {
                        break; // deep marathon run; move to next file starting at clvl 1
                    }
                }
                close();
                if (attempts > files.size() + 1) {
                    throw new IllegalStateException("all trace files are empty" + (earlyOnly ? " (for early-game filter)" : ""));
                }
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
            Iterator<Record> pipe = new FrozenTurnFilter(reader.iterator(), maxFrozenRun, filterStats);
            if (filterLoops) pipe = new BorgLoopFilter(pipe, loopStats);
            it = deathTail > 0 ? new DeathTailFilter(pipe, deathTail, deathStats) : pipe;
            startOfFile = true;
            lastSeq = -1;
            deepSkipped = 0;
            stepState.reset();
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
