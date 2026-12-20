package angband.training.bc;

import angband.training.Snapshot;
import angband.training.TraceReader;
import angband.training.TraceReader.Record;
import angband.training.items.ItemActions;
import angband.training.rl.RlSidecar;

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
    public static final float DEFAULT_EARLY_FRAC = 0.20f;
    /** Default maximum character level emitted by early-game lanes. */
    public static final int DEFAULT_EARLY_MAX_LEV = 8;
    /** Default minimum maxDepth a life must reach to be included in early-game lanes (0 = all lives). */
    public static final int DEFAULT_EARLY_MIN_DEPTH = 5;
    /** Sequence jump larger than this (from dropped frozen/loop runs) resets the LSTM state. */
    private static final long SEQ_RESET_GAP = 20;

    private enum LaneKind { REGULAR, EARLY, SELFPLAY }

    private final List<Path> files;
    private final List<Path> selfplayFiles;
    private final int lanes, steps, maxFrozenRun, deathTail, earlyLanes, selfplayLanes, earlyMaxLev, earlyMinDepth;
    private final boolean filterLoops;
    private final float nonMoveWeight, dangerMult;
    private final Random random;
    private final Deque<Path> queue = new ArrayDeque<>();
    private final Deque<Path> earlyQueue = new ArrayDeque<>();
    private final Deque<Path> selfplayQueue = new ArrayDeque<>();
    private List<Path> earlyFiles = List.of();
    private java.util.Map<Path, List<LifeIndex.Entry>> qualifyingByFile = java.util.Map.of();
    private final Lane[] laneState;
    private final FrozenTurnFilter.Stats filterStats = new FrozenTurnFilter.Stats();
    private final BorgLoopFilter.Stats loopStats = new BorgLoopFilter.Stats();
    private final DeathTailFilter.Stats deathStats = new DeathTailFilter.Stats();
    private final BlockingQueue<Object> ready;
    private final Thread producer;
    private volatile boolean closed;
    private volatile int epoch;
    private volatile int totalLivesIndexed, qualifyingLivesIndexed;
    private volatile long tooLong, records, earlyRecords, selfplayRecords, selfplaySidecarHits;

    public BatchLoader(List<Path> files, int lanes, int steps, long seed) {
        this(files, lanes, steps, seed, DEFAULT_MAX_FROZEN_RUN, DEFAULT_DEATH_TAIL,
                DEFAULT_NON_MOVE_WEIGHT, DEFAULT_DANGER_MULT, true, 0.0f, DEFAULT_EARLY_MAX_LEV,
                DEFAULT_EARLY_MIN_DEPTH, 4);
    }

    public BatchLoader(List<Path> files, int lanes, int steps, long seed,
            int maxFrozenRun, int deathTail, float nonMoveWeight, float dangerMult, int prefetch) {
        this(files, lanes, steps, seed, maxFrozenRun, deathTail, nonMoveWeight, dangerMult,
                true, 0.0f, DEFAULT_EARLY_MAX_LEV, DEFAULT_EARLY_MIN_DEPTH, prefetch);
    }

    public BatchLoader(List<Path> files, int lanes, int steps, long seed,
            int maxFrozenRun, int deathTail, float nonMoveWeight, float dangerMult,
            boolean filterLoops, float earlyFrac, int earlyMaxLev, int prefetch) {
        this(files, lanes, steps, seed, maxFrozenRun, deathTail, nonMoveWeight, dangerMult,
                filterLoops, earlyFrac, earlyMaxLev, DEFAULT_EARLY_MIN_DEPTH, prefetch);
    }

    public BatchLoader(List<Path> files, int lanes, int steps, long seed,
            int maxFrozenRun, int deathTail, float nonMoveWeight, float dangerMult,
            boolean filterLoops, float earlyFrac, int earlyMaxLev, int earlyMinDepth, int prefetch) {
        this(files, List.of(), 0.0f, lanes, steps, seed, maxFrozenRun, deathTail, nonMoveWeight, dangerMult,
                filterLoops, earlyFrac, earlyMaxLev, earlyMinDepth, prefetch);
    }

    public BatchLoader(List<Path> files, List<Path> selfplayFiles, float selfplayFrac, int lanes, int steps, long seed,
            int maxFrozenRun, int deathTail, float nonMoveWeight, float dangerMult,
            boolean filterLoops, float earlyFrac, int earlyMaxLev, int earlyMinDepth, int prefetch) {
        if (files.isEmpty() && (selfplayFiles == null || selfplayFiles.isEmpty())) {
            throw new IllegalArgumentException("no trace files");
        }
        this.files = List.copyOf(files);
        this.selfplayFiles = selfplayFiles == null ? List.of() : List.copyOf(selfplayFiles);
        this.lanes = lanes;
        this.steps = steps;
        this.maxFrozenRun = maxFrozenRun;
        this.deathTail = Math.max(0, deathTail);
        this.nonMoveWeight = nonMoveWeight;
        this.dangerMult = dangerMult;
        this.filterLoops = filterLoops;

        int sl = 0;
        if (!this.selfplayFiles.isEmpty() && selfplayFrac > 0f) {
            if (this.files.isEmpty() || selfplayFrac >= 1f) {
                sl = lanes;
            } else {
                sl = Math.round(lanes * Math.max(0f, Math.min(1f, selfplayFrac)));
                if (lanes > 1) sl = Math.max(1, Math.min(lanes - 1, sl));
            }
        }
        this.selfplayLanes = sl;

        int offlineLanes = lanes - sl;
        int el = 0;
        if (offlineLanes > 0 && earlyFrac > 0f) {
            el = Math.round(offlineLanes * Math.max(0f, Math.min(1f, earlyFrac)));
            if (earlyFrac < 1f && offlineLanes > 1) el = Math.max(1, Math.min(offlineLanes - 1, el));
            else if (earlyFrac >= 1f) el = offlineLanes;
        }
        this.earlyLanes = el;
        this.earlyMaxLev = Math.max(1, earlyMaxLev);
        this.earlyMinDepth = Math.max(0, earlyMinDepth);
        this.random = new Random(seed);
        this.laneState = new Lane[lanes];
        for (int i = 0; i < lanes; i++) {
            LaneKind kind = i < selfplayLanes ? LaneKind.SELFPLAY
                    : (i < selfplayLanes + earlyLanes ? LaneKind.EARLY : LaneKind.REGULAR);
            laneState[i] = new Lane(kind);
        }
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

    public int selfplayLanes() {
        return selfplayLanes;
    }

    /** Frozen-turn, Borg-loop and death-tail filter counters; read while the producer runs, so approximate. */
    public String filterReport() {
        StringBuilder sb = new StringBuilder();
        sb.append(String.format("frozen: kept %,d, dropped %,d in %d runs > %d; ",
                filterStats.kept, filterStats.dropped, filterStats.droppedRuns, maxFrozenRun));
        if (filterLoops) {
            sb.append(String.format("loops: dropped rest %,d (%d loops), tunnel %,d (%d loops), inscribe %,d (%d loops), repeat %,d; ",
                    loopStats.droppedRest, loopStats.restLoops,
                    loopStats.droppedTunnel, loopStats.tunnelLoops,
                    loopStats.droppedInscribe, loopStats.inscribeLoops,
                    loopStats.droppedRepeat));
        }
        sb.append(String.format("death-tail: dropped %,d (%d deaths)",
                deathStats.droppedRecords, deathStats.deathsSeen));
        if (earlyLanes > 0) {
            sb.append(String.format("; early-lanes: %d/%d (clvl<=%d, d>=%d: %,d / %,d = %.1f%%; %d/%d lives)",
                    earlyLanes, lanes, earlyMaxLev, earlyMinDepth, earlyRecords, records,
                    100.0 * earlyRecords / Math.max(1, records),
                    qualifyingLivesIndexed, totalLivesIndexed));
        }
        if (selfplayLanes > 0) {
            sb.append(String.format("; selfplay-lanes: %d/%d (%,d / %,d = %.1f%%, sidecar %.1f%%, %d files)",
                    selfplayLanes, lanes, selfplayRecords, records,
                    100.0 * selfplayRecords / Math.max(1, records),
                    100.0 * selfplaySidecarHits / Math.max(1, selfplayRecords), selfplayFiles.size()));
        }
        return sb.toString();
    }

    @Override
    public void close() {
        closed = true;
        producer.interrupt();
        for (Lane l : laneState) l.close();
    }

    private void initEarlyIndex() {
        java.util.Map<Path, List<LifeIndex.Entry>> all = LifeIndex.loadAll(files);
        java.util.Map<Path, List<LifeIndex.Entry>> qual = new java.util.LinkedHashMap<>();
        List<Path> withQual = new ArrayList<>();
        int totalLives = 0, qualLives = 0;
        for (Path f : files) {
            List<LifeIndex.Entry> list = all.get(f);
            if (list == null || list.isEmpty()) continue;
            totalLives += list.size();
            List<LifeIndex.Entry> kept = new ArrayList<>();
            for (LifeIndex.Entry e : list) {
                if (earlyMinDepth <= 0 || e.maxDepth() >= earlyMinDepth) {
                    kept.add(e);
                }
            }
            if (!kept.isEmpty()) {
                qual.put(f, kept);
                withQual.add(f);
                qualLives += kept.size();
            }
        }
        if (withQual.isEmpty()) {
            // Fallback for tiny test traces with no deep lives: use all available lives.
            System.err.printf("BatchLoader: no lives reached maxDepth >= %d; falling back to all %d lives for early lanes%n",
                    earlyMinDepth, totalLives);
            for (Path f : files) {
                List<LifeIndex.Entry> list = all.get(f);
                if (list != null && !list.isEmpty()) {
                    qual.put(f, list);
                    withQual.add(f);
                    qualLives += list.size();
                }
            }
        }
        this.qualifyingByFile = qual;
        this.earlyFiles = withQual;
        this.totalLivesIndexed = totalLives;
        this.qualifyingLivesIndexed = qualLives;
    }

    private void produce() {
        try {
            if (earlyLanes > 0) {
                initEarlyIndex();
            }
            long[] skips = new long[lanes];
            int[] earlyStartIdx = new int[lanes];
            Path[] first = new Path[lanes];
            for (int i = 0; i < lanes; i++) {
                if (laneState[i].kind == LaneKind.EARLY) {
                    first[i] = nextEarlyFile();
                    List<LifeIndex.Entry> ql = qualifyingByFile.get(first[i]);
                    earlyStartIdx[i] = ql.size() > 1 ? random.nextInt(ql.size()) : 0;
                } else if (laneState[i].kind == LaneKind.SELFPLAY) {
                    first[i] = nextSelfplayFile();
                    long count = recordCount(first[i]);
                    skips[i] = count > 0 ? (long) (random.nextDouble() * count * 0.9) : 0;
                } else {
                    first[i] = nextFile();
                    long count = recordCount(first[i]);
                    skips[i] = count > 0 ? (long) (random.nextDouble() * count * 0.9) : 0;
                }
            }
            java.util.stream.IntStream.range(0, lanes).parallel().forEach(i -> {
                if (laneState[i].kind == LaneKind.EARLY) {
                    laneState[i].openEarly(first[i], earlyStartIdx[i]);
                } else {
                    laneState[i].open(first[i], skips[i]);
                }
            });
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
        if (l.kind == LaneKind.SELFPLAY) selfplayRecords++;
        if (r.snapshot().stat(Snapshot.LEV) <= earlyMaxLev) earlyRecords++;
        int[] symKeys = ItemActions.symbolize(r.snapshot(), r.keys());
        if (encodeStep(r, symKeys, l.stepState, reset, nonMoveWeight, dangerMult, b, i) < 0) tooLong++;
        if (l.kind == LaneKind.SELFPLAY) {
            if (l.sidecar != null) {
                int sIdx = l.sidecar.findIndex(r.seq());
                if (sIdx >= 0) {
                    selfplaySidecarHits++;
                    float rw = Math.max(0f, l.sidecar.restWeight(sIdx));
                    float ret = l.sidecar.mcReturn(sIdx);
                    b.actionWeight[i] *= rw;
                    if (Float.isFinite(ret)) {
                        b.rlReturn[i] = ret;
                        b.rlValueMask[i] = 1f;
                    } else {
                        b.rlReturn[i] = 0f;
                        b.rlValueMask[i] = 0f;
                    }
                } else {
                    // Unscored record (e.g. truncated game at cutoff): keep LSTM warm with zero loss weight.
                    b.actionWeight[i] = 0f;
                    b.rlReturn[i] = 0f;
                    b.rlValueMask[i] = 0f;
                }
            } else {
                b.rlReturn[i] = 0f;
                b.rlValueMask[i] = 0f;
            }
        } else {
            b.rlReturn[i] = 0f;
            b.rlValueMask[i] = 0f;
        }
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
        if (r.keys().length == 0 && r.queuedDirection() == 0) {
            // Context-only LSTM warm-up frame: observation + temporal state are encoded above,
            // while actionMask/actionWeight stay 0 so no decoder loss gradient flows here.
            b.actionMask[i] = 0;
            b.actionWeight[i] = 0f;
            java.util.Arrays.fill(b.actionIn, off, off + ActionCodec.MAX_LEN, ActionCodec.PAD);
            java.util.Arrays.fill(b.actionOut, off, off + ActionCodec.MAX_LEN, ActionCodec.PAD);
            return 0;
        }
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
            List<Path> shuffled = new ArrayList<>(earlyFiles);
            Collections.shuffle(shuffled, random);
            earlyQueue.addAll(shuffled);
        }
        return earlyQueue.poll();
    }

    private Path nextSelfplayFile() {
        if (selfplayQueue.isEmpty()) {
            List<Path> shuffled = new ArrayList<>(selfplayFiles);
            Collections.shuffle(shuffled, random);
            selfplayQueue.addAll(shuffled);
        }
        return selfplayQueue.poll();
    }

    /**
     * Deterministic train/validation split using parent directory + filename hash so identically
     * named files across different DAgger iterations (e.g. iter-01/worker-00, iter-02/worker-00)
     * split independently. Guarantees at least 1 validation file when {@code files.size() >= 2}
     * and {@code validationPercent > 0}.
     */
    public static List<Path> splitByPath(List<Path> files, boolean validation, int validationPercent) {
        if (validationPercent <= 0) return validation ? List.of() : List.copyOf(files);
        List<Path> train = new ArrayList<>();
        List<Path> val = new ArrayList<>();
        for (Path f : files) {
            Path parent = f.getParent();
            String key = (parent != null && parent.getFileName() != null ? parent.getFileName() + "/" : "")
                    + f.getFileName();
            boolean isVal = Math.floorMod(key.hashCode() * 31 + 7, 100) < validationPercent;
            if (isVal) val.add(f);
            else train.add(f);
        }
        if (val.isEmpty() && train.size() >= 2) {
            val.add(train.remove(train.size() - 1));
        } else if (train.isEmpty() && val.size() >= 2) {
            train.add(val.remove(val.size() - 1));
        }
        return validation ? val : train;
    }

    private final class Lane {
        final LaneKind kind;
        TraceReader reader;
        RlSidecar.Table sidecar;
        Iterator<Record> it;
        Path file;
        List<LifeIndex.Entry> qualifying;
        int qIdx;
        long targetLife = -1;
        long lastLife = -1;
        long lastSeq = -1;
        boolean startOfFile;
        final ObservationEncoder.StepState stepState = new ObservationEncoder.StepState();

        Lane(LaneKind kind) {
            this.kind = kind;
        }

        Record next() {
            int poolSize = switch (kind) {
                case EARLY -> earlyFiles.size();
                case SELFPLAY -> selfplayFiles.size();
                case REGULAR -> files.size();
            };
            int maxAttempts = Math.max(1, poolSize + 1);
            for (int attempts = 0; ; ) {
                if (it == null) {
                    switch (kind) {
                        case EARLY -> openEarly(nextEarlyFile(), 0);
                        case SELFPLAY -> open(nextSelfplayFile(), 0);
                        case REGULAR -> open(nextFile(), 0);
                    }
                    attempts++;
                }
                while (it.hasNext()) {
                    Record r = it.next();
                    if (kind != LaneKind.EARLY) return r;
                    if (r.life() == targetLife && r.snapshot().stat(Snapshot.LEV) <= earlyMaxLev) {
                        return r;
                    }
                    if (r.life() < targetLife) {
                        continue;
                    }
                    long minNextLife = r.life() == targetLife ? targetLife + 1 : r.life();
                    while (qIdx < qualifying.size() && qualifying.get(qIdx).life() < minNextLife) {
                        qIdx++;
                    }
                    if (qIdx >= qualifying.size()) {
                        break;
                    }
                    LifeIndex.Entry nextEntry = qualifying.get(qIdx);
                    targetLife = nextEntry.life();
                    if (r.life() == targetLife) {
                        if (r.snapshot().stat(Snapshot.LEV) <= earlyMaxLev) {
                            return r;
                        }
                        continue;
                    }
                    long toSkip = nextEntry.startRec() - reader.recordsRead();
                    if (toSkip > 0) {
                        try {
                            reader.skipRecords(toSkip);
                        } catch (IOException e) {
                            throw new UncheckedIOException(e);
                        }
                        initFilters();
                    }
                }
                close();
                if (attempts > maxAttempts) {
                    throw new IllegalStateException("all trace files are empty (lane kind=" + kind + ")");
                }
            }
        }

        /** Opens a file, skipping its first {@code skip} records without decoding them. */
        void open(Path f, long skip) {
            file = f;
            qualifying = null;
            qIdx = 0;
            targetLife = -1;
            try {
                reader = new TraceReader(file);
                if (skip > 0) reader.skipRecords(skip);
                Path rlw = kind == LaneKind.SELFPLAY ? RlSidecar.forTrace(file) : null;
                sidecar = (rlw != null && Files.isRegularFile(rlw)) ? RlSidecar.Table.load(rlw) : null;
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            initFilters();
        }

        /** Opens a file for an early-game lane starting at qualifying life {@code startQualIdx}. */
        void openEarly(Path f, int startQualIdx) {
            file = f;
            qualifying = qualifyingByFile.get(f);
            qIdx = Math.min(startQualIdx, qualifying.size() - 1);
            LifeIndex.Entry entry = qualifying.get(qIdx);
            targetLife = entry.life();
            try {
                reader = new TraceReader(file);
                if (entry.startRec() > 0) reader.skipRecords(entry.startRec());
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            initFilters();
        }

        private void initFilters() {
            Iterator<Record> pipe = new FrozenTurnFilter(reader.iterator(), maxFrozenRun, filterStats);
            // Filter rest/tunnel/repeat loops on both offline and self-play lanes; keep death tails
            // on self-play lanes because Phase 4B handles fatal-floor masking via .rlw sidecars
            // while retaining fatal-visit returns for the AWR critic V(s).
            if (filterLoops) pipe = new BorgLoopFilter(pipe, loopStats);
            if (kind != LaneKind.SELFPLAY && deathTail > 0) {
                pipe = new DeathTailFilter(pipe, deathTail, deathStats);
            }
            it = pipe;
            startOfFile = true;
            lastSeq = -1;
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
            sidecar = null;
            it = null;
            qualifying = null;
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
