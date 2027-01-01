package angband.training.bc;

import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.TraceReader;
import angband.training.TraceReader.Record;
import angband.training.TraceWriter;
import angband.training.items.ItemActions;
import angband.training.nav.NavExecutor;
import angband.training.nav.PackInfo;
import angband.training.store.StoreScreen;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicLong;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Offline tactical-corpus extractor (tactical-specialist plan, Component 2 / Phase 4.2).
 *
 * <p>Streams the raw Borg corpus through {@link FrozenTurnFilter} + {@link BorgLoopFilter}
 * + {@link DeathTailFilter}(50) <em>once, on full-resolution lives, before any stripping</em>,
 * then keeps only the frames {@code BcPolicyV2} would actually see in live
 * {@code --nav-mode learned} play (the {@code NavExecutor} Guards 1-5 plus a breeder
 * disengagement tail), writing them as {@code <out>/train/worker-%02d.btr.zst} and
 * {@code <out>/val/worker-%02d.btr.zst}:
 * <ul>
 *   <li>tactical frames are written with their Borg keys ({@code actionMask = 1});</li>
 *   <li>up to {@value #WARMUP_K} leading non-tactical frames (plus peak/poison breeder-sighting
 *       frames and merged gaps) are written as context-only records ({@code nkeys = 0}) so the
 *       LSTM {@code (h, c)} and {@code ObservationEncoder.StepState} warm up exactly as in live
 *       {@code BcPlay};</li>
 *   <li>clips are separated by an {@value #OUT_SEQ_GAP} sequence gap and fresh synthetic
 *       {@code life} ids, so {@link BatchLoader} resets recurrent state between encounters.</li>
 * </ul>
 *
 * <p>Input files are split via {@link BatchLoader#split} so a 5% held-out {@code val_offline}
 * split is a strict subset of a 10% validation split (zero train/val leakage when monitoring
 * {@code --extra-val-dir} during fine-tuning). Train split only: breeder-outbreak clips are
 * emitted 3x, acute-survival-recovery clips 2x, and L1-4 early clips 1.25x (one extra copy for
 * one in four, by deterministic hash). In a single pass per input file, copy {@code p = 0..extra}
 * is written directly into shard {@code (baseShard + p) % numShards}, so no shard ever contains
 * two copies of the same clip when {@code shards >= 3}. Validation files are emitted once, 100%
 * natural (no upsampling, no fallback anchors).
 *
 * <p>Train on the output with:
 * <pre>
 * BcTrain --val-dir &lt;out&gt;/val --extra-val-dir data/20261119-213357 \
 *         --death-tail 0 --no-loop-filter --early-frac 0.0 --non-move-weight 1.0 \
 *         --lr 2e-5 --min-lr 2e-6 &lt;out&gt;/train
 * </pre>
 *
 * <p>Usage: TacticalTraceExtractor [options] &lt;trace files or dirs&gt;...
 */
public final class TacticalTraceExtractor {

    /** Sequence gap inserted before every emitted clip (matches {@link DaggerFilter}). */
    static final long OUT_SEQ_GAP = 100L;
    /** Leading non-tactical context frames prepended to each clip. */
    static final int WARMUP_K = 10;
    /** Non-tactical gap bridged into one clip (normal floors). */
    static final int GAP_NORMAL = 3;
    /** Non-tactical gap bridged into one clip on breeder floors. */
    static final int GAP_BREEDER = 12;
    /** {@code floorMaxBreeders} at/above which the wider breeder gap applies. */
    static final int BREEDER_GAP_MIN = 2;
    /** {@code floorMaxBreeders} at/above which the disengagement tail applies. */
    static final int BREEDER_TAIL_MIN = 3;
    /** Immediate post-combat frames kept as the breeder disengagement tail. */
    static final int DISENGAGE_TAIL = 3;
    /** Death tail trimmed by {@link DeathTailFilter} on raw lives before clipping. */
    static final int DEATH_TAIL = 50;
    /** LOS breeder count (or floor maximum) marking a breeder-outbreak clip. */
    static final int BREEDER_OUTBREAK_LOS = 2;
    static final int BREEDER_OUTBREAK_FLOOR = 3;
    /** First-frame character level at/below which a clip counts as early. */
    static final int EARLY_MAX_LEV = 4;
    /** 1-in-N sampling of long non-tactical dungeon segments as fallback anchor clips. */
    static final int FALLBACK_SAMPLE_DENOM = 20;
    /** Minimum length of a non-tactical dungeon segment to be a fallback anchor candidate. */
    static final int FALLBACK_MIN_LEN = 8;

    /** Default number of output shards per split. */
    static final int DEFAULT_SHARDS = 12;

    /** Upsampling class of an emitted clip (train split only; val is always 1x). */
    enum Category { BREEDER, SURVIVAL, EARLY, FALLBACK, GENERAL }

    /** One frame inside a clip: tactical (labeled) or context-only warm-up. */
    record Entry(Record record, boolean labeled) {}

    /** One assembled encounter clip ready to write. */
    record Clip(List<Entry> entries, Category category, int firstLev,
                int maxLosBreeders, int floorMaxBreeders) {}

    @FunctionalInterface
    interface ClipSink {
        void accept(Clip clip, int extraCopies) throws IOException;
    }

    public record Config(Path out, int valPercent, int threads, int shards, long seed,
                         int deathTail, int maxFiles) {
        public static Config defaults() {
            return new Config(Path.of("runs/tactical-data-v1"), 10, 6, DEFAULT_SHARDS, 1L,
                    DEATH_TAIL, Integer.MAX_VALUE);
        }
    }

    /** Aggregated extraction diagnostics (thread-safe). */
    public static final class Stats {
        final AtomicLong filesRead = new AtomicLong();
        final AtomicLong filesSkippedEmpty = new AtomicLong();
        final AtomicLong livesSeen = new AtomicLong();
        final AtomicLong recordsIn = new AtomicLong();
        final AtomicLong helperOwned = new AtomicLong();
        final AtomicLong clipsUnique = new AtomicLong();
        final AtomicLong clipsWritten = new AtomicLong();
        final AtomicLong clipsUpsampledExtra = new AtomicLong();
        final AtomicLong labeledOut = new AtomicLong();
        final AtomicLong contextOut = new AtomicLong();
        final AtomicLong breederClips = new AtomicLong();
        final AtomicLong survivalClips = new AtomicLong();
        final AtomicLong earlyClips = new AtomicLong();
        final AtomicLong fallbackClips = new AtomicLong();

        public String report(Path out, double seconds) {
            long labeled = labeledOut.get(), ctx = contextOut.get();
            return String.format(Locale.ROOT,
                    "TacticalTraceExtractor report (%.1fs):%n"
                    + "  output          : %s (%d files read, %d empty skipped)%n"
                    + "  lives seen      : %,d%n"
                    + "  records in      : %,d (helper/NavExecutor-owned excluded: %,d)%n"
                    + "  clips unique    : %,d (breeder %,d, survival %,d, early %,d, fallback %,d)%n"
                    + "  clips written   : %,d (%,d unique + %,d upsampled extra)%n"
                    + "  records out     : %,d labeled + %,d context (%.1f%% labeled)%n",
                    seconds, out, filesRead.get(), filesSkippedEmpty.get(),
                    livesSeen.get(), recordsIn.get(), helperOwned.get(),
                    clipsUnique.get(), breederClips.get(), survivalClips.get(),
                    earlyClips.get(), fallbackClips.get(),
                    clipsWritten.get(), clipsUnique.get(), clipsUpsampledExtra.get(),
                    labeled, ctx, 100.0 * labeled / Math.max(1L, labeled + ctx));
        }
    }

    private static void usage() {
        System.err.println("""
                usage: TacticalTraceExtractor [options] <trace files or dirs>...
                  --out DIR          output dir (train -> train/worker-*.btr.zst, val -> val/worker-*.btr.zst;
                                     default runs/tactical-data-v1)
                  --val-percent P    trace files held out for validation, unweighted (default 10)
                  --threads T        parallel worker threads (default 6)
                  --shards N         output shards per split (default 12; >=3 spreads upsampled copies across shards)
                  --seed S           deterministic upsampling-hash seed (default 1)
                  --death-tail N     DeathTailFilter tail on raw lives (default 50)
                  --files N          limit total trace files scanned (default all)
                """);
        System.exit(2);
    }

    public static void main(String[] args) throws Exception {
        Config cfg = Config.defaults();
        Path out = cfg.out();
        int valPercent = cfg.valPercent(), threads = cfg.threads(), shards = cfg.shards(), maxFiles = cfg.maxFiles();
        long seed = cfg.seed();
        int deathTail = cfg.deathTail();
        List<Path> roots = new ArrayList<>();
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--out" -> out = Path.of(args[++i]);
                case "--val-percent" -> valPercent = Integer.parseInt(args[++i]);
                case "--threads" -> threads = Math.max(1, Integer.parseInt(args[++i]));
                case "--shards" -> shards = Math.max(1, Integer.parseInt(args[++i]));
                case "--seed" -> seed = Long.parseLong(args[++i]);
                case "--death-tail" -> deathTail = Integer.parseInt(args[++i]);
                case "--files" -> maxFiles = Integer.parseInt(args[++i]);
                case "-h", "--help" -> usage();
                default -> {
                    if (args[i].startsWith("--")) usage();
                    roots.add(Path.of(args[i]));
                }
            }
        }
        if (roots.isEmpty()) usage();
        long t0 = System.nanoTime();
        Stats stats = run(roots, new Config(out, valPercent, threads, shards, seed, deathTail, maxFiles));
        String report = stats.report(out, (System.nanoTime() - t0) / 1e9);
        System.out.print(report);
        Files.createDirectories(out);
        Files.writeString(out.resolve("run.txt"),
                "args: " + String.join(" ", args) + "\n" + report
                + "\nTrain with: BcTrain --val-dir " + out.resolve("val")
                + " --extra-val-dir data/20261119-213357"
                + " --death-tail 0 --no-loop-filter --early-frac 0.0"
                + " --non-move-weight 1.0 --lr 2e-5 --min-lr 2e-6 "
                + out.resolve("train") + "\n");
    }

    /** Extracts all files under {@code roots}; returns aggregated stats. */
    public static Stats run(List<Path> roots, Config cfg) throws Exception {
        List<Path> all = BatchLoader.findTraces(roots);
        if (all.size() > cfg.maxFiles()) all = new ArrayList<>(all.subList(0, cfg.maxFiles()));
        if (all.isEmpty()) throw new IllegalArgumentException("no .btr / .btr.zst files under " + roots);
        // Use BatchLoader.split (matching BcTrain and SkillExampleExtractor): split(..., 5) is a
        // strict subset of split(..., 10), guaranteeing zero train/val leakage when monitoring
        // held-out val_offline (--extra-val-dir) during Phase 4.2 fine-tuning.
        List<Path> trainFiles = new ArrayList<>(BatchLoader.split(all, false, cfg.valPercent()));
        List<Path> valFiles = new ArrayList<>(BatchLoader.split(all, true, cfg.valPercent()));
        if (cfg.valPercent() > 0 && all.size() >= 2) {
            if (valFiles.isEmpty()) {
                valFiles.add(trainFiles.remove(trainFiles.size() - 1));
            } else if (trainFiles.isEmpty()) {
                trainFiles.add(valFiles.remove(valFiles.size() - 1));
            }
        }
        int trainShards = Math.max(1, cfg.shards());
        int valShards = Math.min(trainShards, Math.max(1, valFiles.size()));
        int workerThreads = Math.max(1, Math.min(cfg.threads(), all.size()));
        try (WriterPool pool = new WriterPool(cfg.out(), trainShards, valShards)) {
            Stats stats = new Stats();
            ExecutorService poolExec = Executors.newFixedThreadPool(workerThreads);
            try {
                List<Future<?>> futures = new ArrayList<>();
                for (int i = 0; i < trainFiles.size(); i++) {
                    Path f = trainFiles.get(i);
                    int shard = i % trainShards;
                    futures.add(poolExec.submit(() -> {
                        processFile(f, false, shard, cfg, pool, stats);
                        return null;
                    }));
                }
                for (int i = 0; i < valFiles.size(); i++) {
                    Path f = valFiles.get(i);
                    int shard = i % valShards;
                    futures.add(poolExec.submit(() -> {
                        processFile(f, true, shard, cfg, pool, stats);
                        return null;
                    }));
                }
                for (Future<?> fut : futures) fut.get();
            } finally {
                poolExec.shutdownNow();
            }
            return stats;
        }
    }

    /** Processes one file in a single pass, fanning upsampled train copies across distinct shards. */
    private static void processFile(Path file, boolean isVal, int baseShard, Config cfg,
                                    WriterPool pool, Stats stats) throws IOException {
        if (Files.size(file) == 0L) {
            stats.filesSkippedEmpty.incrementAndGet();
            System.err.println("warning: skipping 0-byte trace file " + file);
            return;
        }
        stats.filesRead.incrementAndGet();
        try (TraceReader reader = new TraceReader(file)) {
            Iterator<Record> pipe = new FrozenTurnFilter(
                    reader.iterator(), BatchLoader.DEFAULT_MAX_FROZEN_RUN, new FrozenTurnFilter.Stats());
            pipe = new BorgLoopFilter(pipe, new BorgLoopFilter.Stats());
            if (cfg.deathTail() > 0) {
                pipe = new DeathTailFilter(pipe, cfg.deathTail(), new DeathTailFilter.Stats());
            }
            int shardCount = pool.numShards(isVal);
            LifeProcessor proc = new LifeProcessor(isVal, cfg.seed(), stats, (clip, extra) -> {
                int copies = isVal ? 1 : (1 + extra);
                for (int p = 0; p < copies; p++) {
                    int shard = (baseShard + p) % shardCount;
                    pool.write(isVal, shard, clip, stats);
                    if (p > 0) stats.clipsUpsampledExtra.incrementAndGet();
                }
            });
            proc.process(pipe);
        }
    }

    /**
     * In-memory extraction used by tests: applies the same filters and guard/clip logic as a
     * file pass and returns every clip that would be written in copy {@code pass}
     * (pass 0 = unique clips; pass &gt; 0 = only the clips with an extra copy {@code >= pass}).
     */
    static List<Clip> extractClips(List<Record> records, boolean isVal, int pass, long seed) {
        List<Clip> out = new ArrayList<>();
        Iterator<Record> pipe = new DeathTailFilter(
                new BorgLoopFilter(
                        new FrozenTurnFilter(records.iterator(), BatchLoader.DEFAULT_MAX_FROZEN_RUN,
                                new FrozenTurnFilter.Stats()),
                        new BorgLoopFilter.Stats()),
                DEATH_TAIL, new DeathTailFilter.Stats());
        try {
            new LifeProcessor(isVal, seed, null, (clip, extra) -> {
                if (pass == 0 || pass <= extra) out.add(clip);
            }).process(pipe);
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
        return out;
    }

    /** Extra upsampling passes a clip receives in the train split (0 for val/general). */
    static int extraPasses(Clip clip, boolean isVal, long seed, long clipOrdinal) {
        if (isVal) return 0;
        return switch (clip.category()) {
            case BREEDER -> 2; // 3x total
            case SURVIVAL -> 1; // 2x total
            case EARLY -> Math.floorMod(hash(seed, clipOrdinal), 4) == 0 ? 1 : 0; // 1.25x overall
            default -> 0;
        };
    }

    static long hash(long seed, long ordinal) {
        long h = seed ^ (ordinal * 0x9E3779B97F4A7C15L);
        h ^= h >>> 33;
        h *= 0xC2B2AE3D27D4EB4FL;
        h ^= h >>> 33;
        return h;
    }

    // =========================================================================
    // Guard helpers (aligned with NavExecutor Guards 1-5 and BcPlay helpers)
    // =========================================================================

    /** Aggressive town enemies (mirrors {@code NavExecutor.AGGRESSIVE_TOWN_ENEMIES}). */
    private static final String[] AGGRESSIVE_TOWN_ENEMIES = {
            "fang", "grip", "cutpurse", "soldier", "acolyte", "apprentice",
            "squint-eyed rogue", "filthy street urchin", "battle-scarred veteran",
            "mean-looking mercenar", "wild cat", "scrawny cat", "scruffy little dog", "bullroarer"
    };

    private static final Pattern MONLIST_LOC =
            Pattern.compile("(\\d+)\\s+[NS]\\s+(\\d+)\\s+[EW]");

    static int leadingKey(int[] keys) {
        if (keys == null) return 0;
        int i = 0;
        while (i < keys.length && (keys[i] == Keys.ESCAPE || keys[i] == Keys.ENTER)) i++;
        return i < keys.length ? keys[i] : 0;
    }

    static boolean isRecallPrompt(Snapshot s) {
        String r0 = s.row(0).toLowerCase(Locale.ROOT);
        return r0.contains("set recall depth to current depth")
                || r0.contains("word of recall is already active");
    }

    /**
     * True for helper-owned / NavExecutor-owned frames the policy must never learn to fight:
     * stores, home, gear management, Borg housekeeping, auto-study, and recall confirmations.
     */
    static boolean isHelperOwned(Snapshot s, int[] keys) {
        if (keys == null || keys.length == 0 || s.isDead()) return true;
        if (StoreScreen.isRealStore(s) || ItemActions.inStore(s) || BcPlay.isHome(s)) return true;
        if (BcPlay.isGearMgmtCommand(keys) || BcPlay.isBorgHousekeeping(keys)) return true;
        if (leadingKey(keys) == 'G') return true; // auto-study (BcPlay, --no-auto-study off)
        return isRecallPrompt(s);
    }

    /** True for the door-close / stairs / directional step-away actions kept as a breeder disengagement tail. */
    static boolean isDisengagementAction(int[] keys) {
        int k = leadingKey(keys);
        return k == 'c' || k == '>' || k == '<'
                || (k >= '1' && k <= '9' && k != '5');
    }

    /**
     * Town-enemy adjacency without {@code FloorMemory}: single-monster MONLIST rows carry exact
     * {@code dy N/S dx E/W} offsets; multi-monster stacks fall back to the adjacent map glyph.
     */
    static boolean hasAdjacentAggressiveTownEnemy(Snapshot s) {
        for (int y = 0; y < Snapshot.ROWS; y++) {
            String trimmed = s.panelRow(Snapshot.MONLIST, y).strip();
            if (trimmed.isBlank()
                    || trimmed.startsWith("You can see")
                    || trimmed.startsWith("You can sense")
                    || trimmed.startsWith("You are aware of")
                    || (trimmed.contains("...and") && trimmed.contains("others."))) {
                continue;
            }
            if (trimmed.contains("Your hallucinations are too wild")) {
                return false;
            }
            String low = trimmed.toLowerCase(Locale.ROOT);
            boolean aggressive = false;
            for (String name : AGGRESSIVE_TOWN_ENEMIES) {
                if (low.contains(name)) { aggressive = true; break; }
            }
            if (!aggressive) continue;
            Matcher m = MONLIST_LOC.matcher(trimmed);
            if (m.find()) {
                if (Math.max(Integer.parseInt(m.group(1)), Integer.parseInt(m.group(2))) <= 1) {
                    return true;
                }
                continue;
            }
            int[] at = ObservationEncoder.findPlayer(s);
            if (at == null || trimmed.length() < 3
                    || !Character.isLetter(trimmed.charAt(0)) || trimmed.charAt(1) != ' ') {
                continue;
            }
            char glyph = trimmed.charAt(0);
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    if (dx == 0 && dy == 0) continue;
                    int x = at[0] + dx, yy = at[1] + dy;
                    if (x >= 0 && x < Snapshot.COLS && yy >= 0 && yy < Snapshot.ROWS
                            && s.charAt(x, yy) == glyph) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // =========================================================================
    // Per-life clip assembly
    // =========================================================================

    private static final class LifeProcessor {
        private final boolean isVal;
        private final long seed;
        private final Stats stats; // may be null in tests
        private final ClipSink sink;

        // Per-life state.
        private long life = -1;
        private boolean hasPrev;
        private int prevChp;
        private int prevDepth = -1;
        private int floorMaxBreeders;
        private Record peakBreederSighting;
        private boolean peakHasPoisonBreeder;
        private Record poisonBreederSighting;
        private int guard2Cooldown;
        private boolean prevGuard3;
        private int disengageTailRemaining;
        private long clipOrdinal;

        // Clip assembly state.
        private final List<Entry> current = new ArrayList<>();
        private boolean clipOpen;
        private final Deque<Record> warmup = new ArrayDeque<>();
        private final Deque<Record> pendingGap = new ArrayDeque<>();
        /** Last WARMUP_K + FALLBACK_MIN_LEN non-tactical frames before the next clip. */
        private final Deque<Record> recentNonTactical = new ArrayDeque<>();
        private ClipStats clipStats;

        // PackInfo cache keyed on exact panel chars (via Snapshot.samePanelChars) + status/food buckets.
        private Snapshot cachedPackSnap;
        private PackInfo cachedPack;
        private int cachedStatusSig;

        LifeProcessor(boolean isVal, long seed, Stats stats, ClipSink sink) {
            this.isVal = isVal;
            this.seed = seed;
            this.stats = stats;
            this.sink = sink;
        }

        void process(Iterator<Record> it) throws IOException {
            while (it.hasNext()) {
                ingest(it.next());
            }
            flushClip();
        }

        private void ingest(Record r) throws IOException {
            Snapshot s = r.snapshot();
            int depth = s.stat(Snapshot.DEPTH);
            int chp = s.stat(Snapshot.CHP);
            if (stats != null) stats.recordsIn.incrementAndGet();
            if (r.life() != life) {
                flushClip();
                resetLife(r.life());
                if (stats != null) stats.livesSeen.incrementAndGet();
            }
            if (hasPrev && depth != prevDepth) {
                flushClip();
                resetFloor();
            }

            BreederCatalog.BreederStats br = BreederCatalog.parse(s);
            if (depth > 0) {
                int det = br.allDetectedTotal();
                if (det > floorMaxBreeders) {
                    floorMaxBreeders = det;
                    peakBreederSighting = r;
                    peakHasPoisonBreeder = br.anyPoisonBreeder();
                } else if (det > 0 && det == floorMaxBreeders
                        && !peakHasPoisonBreeder && br.anyPoisonBreeder()) {
                    peakBreederSighting = r;
                    peakHasPoisonBreeder = true;
                }
                if (br.anyPoisonBreeder() && poisonBreederSighting == null) {
                    poisonBreederSighting = r;
                }
            }
            boolean visibleMonsters = depth > 0 && BcPlay.hasVisibleMonsters(s);
            boolean helperOwned = isHelperOwned(s, r.keys());
            if (helperOwned && stats != null) stats.helperOwned.incrementAndGet();

            boolean tactical = false;
            boolean guard3 = visibleMonsters;
            if (!helperOwned) {
                boolean guard1 = !ItemActions.waitsForCommand(s);
                boolean guard2 = false;
                boolean unseen = NavExecutor.hasUnseenThreatMessage(s);
                if (unseen) {
                    guard2 = true;
                } else if (hasPrev && chp < prevChp) {
                    boolean visibleThreat = depth > 0 ? visibleMonsters
                            : hasAdjacentAggressiveTownEnemy(s);
                    guard2 = visibleThreat
                            || !NavExecutor.isPureStarvationDrain(s, packFor(s), prevChp, chp, false, false);
                }
                if (guard2) {
                    guard2Cooldown = NavExecutor.UNSEEN_THREAT_COOLDOWN;
                    tactical = true;
                } else if (guard2Cooldown > 0) {
                    guard2Cooldown--;
                    tactical = true;
                }
                tactical = tactical || guard1 || guard3;
                if (!tactical) {
                    if (depth == 0) {
                        boolean lowHp = s.stat(Snapshot.MHP) > 0 && chp * 2 < s.stat(Snapshot.MHP);
                        if (lowHp || hasAdjacentAggressiveTownEnemy(s) || packFor(s).anyBadStatus()) {
                            tactical = true;
                        }
                    } else if (depth > 0 && NavExecutor.needsAcuteSelfCareHandoff(s, packFor(s))) {
                        tactical = true;
                    }
                }

                // Breeder disengagement tail: 3 steps after Guard 3 clears on a breeder floor,
                // keep door-close / stairs / step-away actions as labeled frames. Re-entering
                // LOS resets the tail counter so the next disengage gets a full window.
                if (guard3) {
                    disengageTailRemaining = 0;
                } else if (disengageTailRemaining > 0) {
                    if (isDisengagementAction(r.keys())) tactical = true;
                    disengageTailRemaining--;
                } else if (prevGuard3 && depth > 0 && floorMaxBreeders >= BREEDER_TAIL_MIN) {
                    disengageTailRemaining = DISENGAGE_TAIL - 1;
                    if (isDisengagementAction(r.keys())) tactical = true;
                }
            }
            prevGuard3 = guard3 && !helperOwned;

            if (tactical) {
                addTactical(r, br);
            } else {
                addNonTactical(r);
            }
            hasPrev = true;
            prevChp = chp;
            prevDepth = depth;
        }

        private void addTactical(Record r, BreederCatalog.BreederStats br) throws IOException {
            if (!clipOpen) {
                tryEmitFallback();
                current.clear();
                // Prepend peak breeder sighting (and poison breeder sighting if distinct) as
                // context-only frames so ObservationEncoder.StepState reproduces both
                // floorMaxBreeders and floorPoisonBreederSeen when this clip starts.
                Record prependPeak = (peakBreederSighting != null
                        && peakBreederSighting.seq() != r.seq()
                        && !containsSeq(warmup, peakBreederSighting.seq()))
                        ? peakBreederSighting : null;
                Record prependPoison = (!peakHasPoisonBreeder
                        && poisonBreederSighting != null
                        && poisonBreederSighting.seq() != r.seq()
                        && (peakBreederSighting == null
                                || poisonBreederSighting.seq() != peakBreederSighting.seq())
                        && !containsSeq(warmup, poisonBreederSighting.seq()))
                        ? poisonBreederSighting : null;
                if (prependPeak != null && prependPoison != null) {
                    if (prependPoison.seq() < prependPeak.seq()) {
                        current.add(new Entry(prependPoison, false));
                        current.add(new Entry(prependPeak, false));
                    } else {
                        current.add(new Entry(prependPeak, false));
                        current.add(new Entry(prependPoison, false));
                    }
                } else if (prependPeak != null) {
                    current.add(new Entry(prependPeak, false));
                } else if (prependPoison != null) {
                    current.add(new Entry(prependPoison, false));
                }
                for (Record w : warmup) current.add(new Entry(w, false));
                warmup.clear();
                recentNonTactical.clear();
                clipStats = new ClipStats();
                clipOpen = true;
            }
            for (Record g : pendingGap) current.add(new Entry(g, false));
            pendingGap.clear();
            current.add(new Entry(r, true));
            clipStats.observe(r, br, floorMaxBreeders, packIfHungry(r.snapshot()));
        }

        private static boolean containsSeq(Deque<Record> deque, long seq) {
            for (Record w : deque) {
                if (w.seq() == seq) return true;
            }
            return false;
        }

        /**
         * Train split only: samples ~1-in-{@value #FALLBACK_SAMPLE_DENOM} long non-tactical
         * dungeon runs as a 1x fallback anchor clip (the first {@value #FALLBACK_MIN_LEN} frames
         * of the {@code WARMUP_K + FALLBACK_MIN_LEN} non-tactical window preceding a clip).
         */
        private void tryEmitFallback() throws IOException {
            if (isVal) return;
            if (recentNonTactical.size() < WARMUP_K + FALLBACK_MIN_LEN) return;
            List<Record> window = new ArrayList<>(recentNonTactical);
            boolean sampled = Math.floorMod(hash(seed, clipOrdinal), FALLBACK_SAMPLE_DENOM) == 0;
            if (sampled) {
                for (int i = 0; i < FALLBACK_MIN_LEN; i++) {
                    Record rec = window.get(i);
                    if (!depthIsDungeon(rec) || isHelperOwned(rec.snapshot(), rec.keys())) {
                        sampled = false;
                        break;
                    }
                }
            }
            if (!sampled) return;
            clipOrdinal++;
            List<Entry> entries = new ArrayList<>(FALLBACK_MIN_LEN);
            for (int i = 0; i < FALLBACK_MIN_LEN; i++) entries.add(new Entry(window.get(i), true));
            sink.accept(new Clip(entries, Category.FALLBACK, window.get(0).snapshot().stat(Snapshot.LEV), 0, 0), 0);
            if (stats != null) {
                stats.clipsUnique.incrementAndGet();
                stats.fallbackClips.incrementAndGet();
            }
        }

        private void addNonTactical(Record r) throws IOException {
            if (!clipOpen) {
                warmup.addLast(r);
                while (warmup.size() > WARMUP_K) warmup.removeFirst();
                recentNonTactical.addLast(r);
                while (recentNonTactical.size() > WARMUP_K + FALLBACK_MIN_LEN) recentNonTactical.removeFirst();
                return;
            }
            pendingGap.addLast(r);
            int threshold = floorMaxBreeders >= BREEDER_GAP_MIN ? GAP_BREEDER : GAP_NORMAL;
            if (pendingGap.size() > threshold) {
                // Gap too long to bridge: close the clip; its tail becomes warm-up /
                // fallback-window material for the next clip.
                List<Record> gap = new ArrayList<>(pendingGap);
                flushClip();
                int warmKeep = Math.min(WARMUP_K, gap.size());
                warmup.clear();
                for (int i = gap.size() - warmKeep; i < gap.size(); i++) warmup.addLast(gap.get(i));
                recentNonTactical.clear();
                for (int i = Math.max(0, gap.size() - (WARMUP_K + FALLBACK_MIN_LEN)); i < gap.size(); i++) {
                    recentNonTactical.addLast(gap.get(i));
                }
                pendingGap.clear();
            }
        }

        private boolean depthIsDungeon(Record r) {
            return r.snapshot().stat(Snapshot.DEPTH) > 0
                    && !StoreScreen.isRealStore(r.snapshot()) && !ItemActions.inStore(r.snapshot())
                    && !BcPlay.isHome(r.snapshot());
        }

        private void flushClip() throws IOException {
            pendingGap.clear();
            if (!clipOpen) return;
            clipOpen = false;
            Clip clip = new Clip(List.copyOf(current), clipStats.category(),
                    clipStats.firstLev, clipStats.maxLosBreeders, clipStats.floorMaxBreeders);
            current.clear();
            clipStats = null;
            long ordinal = clipOrdinal++;
            if (stats != null) {
                stats.clipsUnique.incrementAndGet();
                switch (clip.category()) {
                    case BREEDER -> stats.breederClips.incrementAndGet();
                    case SURVIVAL -> stats.survivalClips.incrementAndGet();
                    case EARLY -> stats.earlyClips.incrementAndGet();
                    default -> {}
                }
            }
            int extra = extraPasses(clip, isVal, seed, ordinal);
            sink.accept(clip, extra);
        }

        private void resetLife(long newLife) {
            life = newLife;
            hasPrev = false;
            prevChp = 0;
            prevDepth = -1;
            clipOpen = false;
            current.clear();
            warmup.clear();
            pendingGap.clear();
            recentNonTactical.clear();
            clipStats = null;
            cachedPack = null;
            cachedPackSnap = null;
            resetFloor();
        }

        private void resetFloor() {
            floorMaxBreeders = 0;
            peakBreederSighting = null;
            peakHasPoisonBreeder = false;
            poisonBreederSighting = null;
            guard2Cooldown = 0;
            prevGuard3 = false;
            disengageTailRemaining = 0;
            warmup.clear();
            recentNonTactical.clear();
        }

        private PackInfo packFor(Snapshot s) {
            int food = s.stat(Snapshot.FOOD);
            int statusSig = s.row(Snapshot.ROWS - 1).hashCode();
            statusSig = 31 * statusSig + (food > 0 && food < 2000 ? 1 : 0);
            statusSig = 31 * statusSig + (food >= 0 && food < 100 ? 1 : 0);
            statusSig = 31 * statusSig + s.stat(Snapshot.CSP);
            statusSig = 31 * statusSig + s.stat(Snapshot.MSP);
            statusSig = 31 * statusSig + s.stat(Snapshot.CLASS);
            if (cachedPack != null && statusSig == cachedStatusSig
                    && s.samePanelChars(Snapshot.INVEN, cachedPackSnap)
                    && s.samePanelChars(Snapshot.EQUIP, cachedPackSnap)
                    && s.samePanelChars(Snapshot.SPELLS, cachedPackSnap)) {
                return cachedPack;
            }
            cachedPack = PackInfo.fromSnapshot(s);
            cachedPackSnap = s;
            cachedStatusSig = statusSig;
            return cachedPack;
        }

        /** Pack only when the frame might be a hungry-with-food survival candidate. */
        private PackInfo packIfHungry(Snapshot s) {
            if (s.stat(Snapshot.FOOD) >= 2000) {
                String bar = s.row(Snapshot.ROWS - 1);
                if (!bar.contains("Hungry") && !bar.contains("Weak")
                        && !bar.contains("Faint") && !bar.contains("Starving")) {
                    return null;
                }
            }
            return packFor(s);
        }
    }

    private static final class ClipStats {
        int firstLev = -1;
        int maxLosBreeders;
        int floorMaxBreeders;
        boolean anyPoisoned;
        boolean anyHungryWithFood;
        double minHpRatio = Double.POSITIVE_INFINITY;
        double lastHpRatio = Double.NEGATIVE_INFINITY;

        void observe(Record r, BreederCatalog.BreederStats br, int floorMax, PackInfo pack) {
            Snapshot s = r.snapshot();
            if (firstLev < 0) firstLev = s.stat(Snapshot.LEV);
            maxLosBreeders = Math.max(maxLosBreeders, br.losTotal());
            floorMaxBreeders = Math.max(floorMaxBreeders, floorMax);
            if (s.row(Snapshot.ROWS - 1).contains("Poisoned")) anyPoisoned = true;
            if (pack != null && pack.hungryOrWorse() && pack.foodItems() > 0) anyHungryWithFood = true;
            int mhp = s.stat(Snapshot.MHP);
            if (mhp > 0) {
                double ratio = (double) s.stat(Snapshot.CHP) / mhp;
                minHpRatio = Math.min(minHpRatio, ratio);
                lastHpRatio = ratio;
            }
        }

        Category category() {
            if (maxLosBreeders >= BREEDER_OUTBREAK_LOS || floorMaxBreeders >= BREEDER_OUTBREAK_FLOOR) {
                return Category.BREEDER;
            }
            if (anyPoisoned || anyHungryWithFood
                    || (minHpRatio < 0.55 && lastHpRatio >= 0.55)) {
                return Category.SURVIVAL;
            }
            if (firstLev >= 0 && firstLev <= EARLY_MAX_LEV) {
                return Category.EARLY;
            }
            return Category.GENERAL;
        }
    }

    // =========================================================================
    // Output writers
    // =========================================================================

    private static final class WriterPool implements AutoCloseable {
        private final Path trainDir;
        private final Path valDir;
        private final int trainShards;
        private final int valShards;
        private final TraceWriter[] trainWriters;
        private final TraceWriter[] valWriters;
        private final AtomicLong[] trainLives;
        private final AtomicLong[] valLives;

        WriterPool(Path out, int trainShards, int valShards) throws IOException {
            this.trainDir = out.resolve("train");
            this.valDir = out.resolve("val");
            this.trainShards = trainShards;
            this.valShards = valShards;
            this.trainWriters = new TraceWriter[trainShards];
            this.valWriters = new TraceWriter[valShards];
            this.trainLives = new AtomicLong[trainShards];
            this.valLives = new AtomicLong[valShards];
            for (int i = 0; i < trainShards; i++) trainLives[i] = new AtomicLong();
            for (int i = 0; i < valShards; i++) valLives[i] = new AtomicLong();
            Files.createDirectories(trainDir);
            Files.createDirectories(valDir);
        }

        int numShards(boolean isVal) { return isVal ? valShards : trainShards; }

        private synchronized TraceWriter writerFor(boolean isVal, int shard) throws IOException {
            TraceWriter[] arr = isVal ? valWriters : trainWriters;
            TraceWriter tw = arr[shard];
            if (tw == null) {
                Path dir = isVal ? valDir : trainDir;
                tw = new TraceWriter(dir.resolve(String.format("worker-%02d.btr.zst", shard)));
                arr[shard] = tw;
            }
            return tw;
        }

        /** Writes one clip with a fresh synthetic life id and an OUT_SEQ_GAP before it. */
        void write(boolean isVal, int shard, Clip clip, Stats stats) throws IOException {
            TraceWriter tw = writerFor(isVal, shard);
            long labeled = 0, ctx = 0;
            synchronized (tw) {
                long life = (isVal ? valLives[shard] : trainLives[shard]).incrementAndGet();
                tw.advanceSeq(OUT_SEQ_GAP);
                for (Entry e : clip.entries()) {
                    if (e.labeled()) {
                        tw.write(life, e.record().snapshot(), e.record().keys(),
                                e.record().queuedDirection(), e.record().packedPanelOffset());
                        labeled++;
                    } else {
                        tw.writeContext(life, e.record().snapshot(), e.record().packedPanelOffset());
                        ctx++;
                    }
                }
            }
            if (stats != null) {
                if (labeled > 0) stats.labeledOut.addAndGet(labeled);
                if (ctx > 0) stats.contextOut.addAndGet(ctx);
                stats.clipsWritten.incrementAndGet();
            }
        }

        @Override
        public void close() throws IOException {
            IOException first = null;
            for (TraceWriter tw : trainWriters) {
                if (tw != null) {
                    try { tw.close(); } catch (IOException e) { if (first == null) first = e; }
                }
            }
            for (TraceWriter tw : valWriters) {
                if (tw != null) {
                    try { tw.close(); } catch (IOException e) { if (first == null) first = e; }
                }
            }
            if (first != null) throw first;
        }
    }

    private TacticalTraceExtractor() {
    }
}
