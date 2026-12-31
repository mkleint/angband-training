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
 * <p>Streams the raw Borg corpus through {@link BorgLoopFilter} + {@link DeathTailFilter}(50)
 * <em>once, on full-resolution lives, before any stripping</em>, then keeps only the frames
 * {@code BcPolicyV2} would actually see in live {@code --nav-mode learned} play (the
 * {@code NavExecutor} Guards 1-5 plus a breeder disengagement tail), writing them as
 * {@code worker-*.btr.zst} clips:
 * <ul>
 *   <li>tactical frames are written with their Borg keys ({@code actionMask = 1});</li>
 *   <li>up to {@value #WARMUP_K} leading non-tactical frames (plus breeder-sighting frames and
 *       merged gaps) are written as context-only records ({@code nkeys = 0}) so the LSTM
 *       {@code (h, c)} and {@code ObservationEncoder.StepState} warm up exactly as in live
 *       {@code BcPlay};</li>
 *   <li>clips are separated by an {@value #OUT_SEQ_GAP} sequence gap and fresh synthetic
 *       {@code life} ids, so {@link BatchLoader} resets recurrent state between encounters.</li>
 * </ul>
 *
 * <p>Train split only: breeder-outbreak clips are emitted 3x, acute-survival-recovery clips
 * 2x, and L1-4 early clips 1.25x (one extra copy for one in four, by deterministic hash).
 * Extra copies are written in re-stream passes into <em>different</em> worker shards, so no
 * shard ever contains two copies of the same clip. Validation files are emitted once, 100%
 * natural. Train on the output with
 * {@code BcTrain --death-tail 0 --no-loop-filter --early-frac 0.0 --non-move-weight 1.0}
 * (filters were already applied here; re-applying them would corrupt clip boundaries).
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

    /** Upsampling class of an emitted clip (train split only; val is always 1x). */
    enum Category { BREEDER, SURVIVAL, EARLY, FALLBACK, GENERAL }

    /** One frame inside a clip: tactical (labeled) or context-only warm-up. */
    record Entry(Record record, boolean labeled) {}

    /** One assembled encounter clip ready to write. */
    record Clip(List<Entry> entries, Category category, int firstLev,
                int maxLosBreeders, int floorMaxBreeders) {}

    interface ClipSink {
        void accept(Clip clip) throws IOException;
    }

    public record Config(Path out, int valPercent, int threads, long seed,
                         int deathTail, int maxFiles) {
        public static Config defaults() {
            return new Config(Path.of("runs/tactical-data-v1"), 10, 6, 1L, DEATH_TAIL, Integer.MAX_VALUE);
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
                    + "  clips written   : %,d unique + %,d upsampled extra%n"
                    + "  records out     : %,d labeled + %,d context (%.1f%% labeled)%n",
                    seconds, out, filesRead.get(), filesSkippedEmpty.get(),
                    livesSeen.get(), recordsIn.get(), helperOwned.get(),
                    clipsUnique.get(), breederClips.get(), survivalClips.get(),
                    earlyClips.get(), fallbackClips.get(),
                    clipsUnique.get(), clipsUpsampledExtra.get(),
                    labeled, ctx, 100.0 * labeled / Math.max(1L, labeled + ctx));
        }
    }

    private static void usage() {
        System.err.println("""
                usage: TacticalTraceExtractor [options] <trace files or dirs>...
                  --out DIR          output dir (train -> worker-*.btr.zst, val -> val/worker-*.btr.zst;
                                     default runs/tactical-data-v1)
                  --val-percent P    trace files held out for validation, unweighted (default 10)
                  --threads T        parallel worker files (default 6)
                  --seed S           deterministic upsampling-hash seed (default 1)
                  --death-tail N     DeathTailFilter tail on raw lives (default 50)
                  --files N          limit total trace files scanned (default all)
                """);
        System.exit(2);
    }

    public static void main(String[] args) throws Exception {
        Config cfg = Config.defaults();
        Path out = cfg.out();
        int valPercent = cfg.valPercent(), threads = cfg.threads(), maxFiles = cfg.maxFiles();
        long seed = cfg.seed();
        int deathTail = cfg.deathTail();
        List<Path> roots = new ArrayList<>();
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--out" -> out = Path.of(args[++i]);
                case "--val-percent" -> valPercent = Integer.parseInt(args[++i]);
                case "--threads" -> threads = Math.max(1, Integer.parseInt(args[++i]));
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
        Stats stats = run(roots, new Config(out, valPercent, threads, seed, deathTail, maxFiles));
        String report = stats.report(out, (System.nanoTime() - t0) / 1e9);
        System.out.print(report);
        Files.createDirectories(out);
        Files.writeString(out.resolve("run.txt"),
                "args: " + String.join(" ", args) + "\n" + report
                + "\nTrain with: BcTrain --death-tail 0 --no-loop-filter --early-frac 0.0"
                + " --non-move-weight 1.0 --lr 2e-5 --min-lr 2e-6 <tactical-data>/train\n");
    }

    /** Extracts all files under {@code roots}; returns aggregated stats. */
    public static Stats run(List<Path> roots, Config cfg) throws Exception {
        List<Path> all = BatchLoader.findTraces(roots);
        if (all.size() > cfg.maxFiles()) all = new ArrayList<>(all.subList(0, cfg.maxFiles()));
        if (all.isEmpty()) throw new IllegalArgumentException("no .btr / .btr.zst files under " + roots);
        List<Path> trainFiles = BatchLoader.splitByPath(all, false, cfg.valPercent());
        List<Path> valFiles = BatchLoader.splitByPath(all, true, cfg.valPercent());
        int numShards = Math.max(1, Math.min(cfg.threads(), all.size()));
        try (WriterPool pool = new WriterPool(cfg.out(), numShards)) {
            Stats stats = new Stats();
            ExecutorService poolExec = Executors.newFixedThreadPool(numShards);
            try {
                List<Future<?>> futures = new ArrayList<>();
                for (int i = 0; i < trainFiles.size(); i++) {
                    Path f = trainFiles.get(i);
                    int shard = i % numShards;
                    futures.add(poolExec.submit(() -> {
                        processFile(f, false, shard, cfg, pool, stats);
                        return null;
                    }));
                }
                for (int i = 0; i < valFiles.size(); i++) {
                    Path f = valFiles.get(i);
                    int shard = (trainFiles.size() + i) % numShards;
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

    /** Processes one file: pass 0 (unique clips), then extra upsampling passes for train. */
    private static void processFile(Path file, boolean isVal, int baseShard, Config cfg,
                                    WriterPool pool, Stats stats) throws IOException {
        if (Files.size(file) == 0L) {
            stats.filesSkippedEmpty.incrementAndGet();
            System.err.println("warning: skipping 0-byte trace file " + file);
            return;
        }
        stats.filesRead.incrementAndGet();
        boolean hadExtra = processFilePass(file, isVal, 0, baseShard, cfg, pool, stats);
        // Extra copies re-stream the same file through the same deterministic filters and
        // guards, so clip ordinals (hence upsampling hashes) line up exactly with pass 0.
        for (int pass = 1; pass <= 2 && !isVal && hadExtra; pass++) {
            processFilePass(file, isVal, pass, baseShard, cfg, pool, stats);
        }
    }

    private static boolean processFilePass(Path file, boolean isVal, int pass, int baseShard,
                                           Config cfg, WriterPool pool, Stats stats) throws IOException {
        WriterPool.Writer writer = new WriterPool.Writer(isVal, (baseShard + pass) % pool.numShards());
        try (TraceReader reader = new TraceReader(file)) {
            Iterator<Record> pipe = new DeathTailFilter(
                    new BorgLoopFilter(reader.iterator(), new BorgLoopFilter.Stats()),
                    cfg.deathTail(), new DeathTailFilter.Stats());
            // LifeProcessor only forwards clips this pass owns (pass 0 = unique,
            // pass > 0 = extra copies for clips with enough extra passes).
            LifeProcessor proc = new LifeProcessor(isVal, pass, cfg.seed(), file, stats, clip -> {
                pool.write(writer, clip, stats);
                if (pass > 0) stats.clipsUpsampledExtra.incrementAndGet();
            });
            boolean hadExtra = proc.process(pipe);
            return pass == 0 && hadExtra;
        }
    }

    /**
     * In-memory extraction used by tests: applies the same filters and guard/clip logic as a
     * file pass and returns every clip that would be written in {@code pass}
     * (pass 0 = unique clips; pass &gt; 0 = only the clips with an extra copy in that pass).
     */
    static List<Clip> extractClips(List<Record> records, boolean isVal, int pass, long seed) {
        List<Clip> out = new ArrayList<>();
        Iterator<Record> pipe = new DeathTailFilter(
                new BorgLoopFilter(records.iterator(), new BorgLoopFilter.Stats()),
                DEATH_TAIL, new DeathTailFilter.Stats());
        try {
            // LifeProcessor only forwards clips this pass owns.
            new LifeProcessor(isVal, pass, seed, Path.of("in-memory"), null, out::add).process(pipe);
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

    /** True for the door-close / step-away actions kept as a breeder disengagement tail. */
    static boolean isDisengagementAction(int[] keys) {
        int k = leadingKey(keys);
        return k == 'c' || k == '>' || k == '<' || k == '.' || k == ','
                || (k >= '1' && k <= '9');
    }

    /**
     * Town-enemy adjacency without {@code FloorMemory}: single-monster MONLIST rows carry exact
     * {@code dy N/S dx E/W} offsets; multi-monster stacks fall back to the adjacent map glyph.
     */
    static boolean hasAdjacentAggressiveTownEnemy(Snapshot s) {
        for (int y = 0; y < Snapshot.ROWS; y++) {
            String trimmed = s.panelRow(Snapshot.MONLIST, y).strip();
            if (trimmed.isBlank() || trimmed.startsWith("You can see") || trimmed.startsWith("You can sense")) {
                continue;
            }
            String low = trimmed.toLowerCase(Locale.ROOT);
            boolean aggressive = false;
            for (String name : AGGRESSIVE_TOWN_ENEMIES) {
                if (low.contains(name)) { aggressive = true; break; }
            }
            if (!aggressive) continue;
            Matcher m = MONLIST_LOC.matcher(trimmed);
            if (m.find()) {
                return Math.max(Integer.parseInt(m.group(1)), Integer.parseInt(m.group(2))) <= 1;
            }
            int[] at = ObservationEncoder.findPlayer(s);
            if (at == null || trimmed.length() < 2 || !Character.isLetter(trimmed.charAt(0))) continue;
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
        private final int pass;
        private final long seed;
        private final Path file;
        private final Stats stats; // may be null in tests
        private final ClipSink sink;

        // Per-life state.
        private long life = -1;
        private boolean hasPrev;
        private int prevChp;
        private int prevDepth = -1;
        private int floorMaxBreeders;
        private Record firstBreederSighting;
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
        private boolean hadExtra;

        // PackInfo cache (signature of panels + status row, as in SkillExampleExtractor).
        private PackInfo cachedPack;
        private int cachedInvSig, cachedEqSig, cachedSpSig, cachedStatusSig;

        LifeProcessor(boolean isVal, int pass, long seed, Path file, Stats stats, ClipSink sink) {
            this.isVal = isVal;
            this.pass = pass;
            this.seed = seed;
            this.file = file;
            this.stats = stats;
            this.sink = sink;
        }

        boolean process(Iterator<Record> it) throws IOException {
            while (it.hasNext()) {
                ingest(it.next());
            }
            flushClip();
            return hadExtra;
        }

        private void ingest(Record r) throws IOException {
            Snapshot s = r.snapshot();
            int depth = s.stat(Snapshot.DEPTH);
            int chp = s.stat(Snapshot.CHP);
            // Count input only in pass 0: extra upsampling passes re-stream the same file.
            if (stats != null && pass == 0) stats.recordsIn.incrementAndGet();
            if (r.life() != life) {
                flushClip();
                resetLife(r.life());
                if (stats != null && pass == 0) stats.livesSeen.incrementAndGet();
            }
            if (hasPrev && depth != prevDepth) {
                flushClip();
                resetFloor();
            }

            BreederCatalog.BreederStats br = BreederCatalog.parse(s);
            if (depth > 0) {
                floorMaxBreeders = Math.max(floorMaxBreeders, br.allDetectedTotal());
                if (br.allDetectedTotal() > 0 && firstBreederSighting == null) {
                    firstBreederSighting = r;
                }
            }
            boolean visibleMonsters = depth > 0 && BcPlay.hasVisibleMonsters(s);
            boolean helperOwned = isHelperOwned(s, r.keys());
            if (helperOwned && stats != null && pass == 0) stats.helperOwned.incrementAndGet();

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
                    guard2 = !NavExecutor.isPureStarvationDrain(s, packFor(s), prevChp, chp, false, visibleThreat);
                }
                if (guard2) {
                    guard2Cooldown = NavExecutor.UNSEEN_THREAT_COOLDOWN;
                    tactical = true;
                } else if (guard2Cooldown > 0) {
                    guard2Cooldown--;
                    tactical = true;
                }
                boolean guard4 = depth == 0 && (s.stat(Snapshot.MHP) > 0 && chp * 2 < s.stat(Snapshot.MHP)
                        || packFor(s).anyBadStatus() || hasAdjacentAggressiveTownEnemy(s));
                boolean guard5 = depth > 0 && NavExecutor.needsAcuteSelfCareHandoff(s, packFor(s));
                tactical = tactical || guard1 || guard3 || guard4 || guard5;

                // Breeder disengagement tail: 2-3 steps after Guard 3 clears on a breeder
                // floor, keep door-close / step-away actions as labeled frames.
                if (disengageTailRemaining > 0) {
                    if (!guard3 && isDisengagementAction(r.keys())) tactical = true;
                    disengageTailRemaining--;
                } else if (prevGuard3 && !guard3 && depth > 0 && floorMaxBreeders >= BREEDER_TAIL_MIN) {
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
                // Prepend the first breeder sighting of this floor (if not already in the
                // warm-up window) so StepState.floorMaxBreeders matches live play.
                if (firstBreederSighting != null && firstBreederSighting.seq() != r.seq()
                        && warmup.stream().noneMatch(w -> w.seq() == firstBreederSighting.seq())) {
                    current.add(new Entry(firstBreederSighting, false));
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
            clipStats.observe(r, br, floorMaxBreeders, packIfHungryOrPoisoned(r.snapshot()));
        }

        /**
         * Samples ~1-in-{@value #FALLBACK_SAMPLE_DENOM} long non-tactical dungeon runs as a
         * 1x fallback anchor clip: the first {@value #FALLBACK_MIN_LEN} frames of the
         * {@code WARMUP_K + FALLBACK_MIN_LEN} non-tactical window preceding a clip, which
         * therefore precede the last {@value #WARMUP_K} warm-up frames. Ordinal advances in
         * every pass so tactical-clip hashes stay aligned; only pass 0 writes the clip.
         */
        private void tryEmitFallback() throws IOException {
            if (recentNonTactical.size() < WARMUP_K + FALLBACK_MIN_LEN) return;
            List<Record> window = new ArrayList<>(recentNonTactical);
            boolean sampled = Math.floorMod(hash(seed, clipOrdinal), FALLBACK_SAMPLE_DENOM) == 0;
            if (sampled) {
                for (int i = 0; i < FALLBACK_MIN_LEN; i++) {
                    if (!depthIsDungeon(window.get(i)) || isHelperOwned(window.get(i).snapshot(), window.get(i).keys())) {
                        sampled = false;
                        break;
                    }
                }
            }
            if (!sampled) return;
            clipOrdinal++;
            if (pass != 0) return;
            List<Entry> entries = new ArrayList<>();
            for (int i = 0; i < FALLBACK_MIN_LEN; i++) entries.add(new Entry(window.get(i), true));
            sink.accept(new Clip(entries, Category.FALLBACK, window.get(0).snapshot().stat(Snapshot.LEV), 0, 0));
            // labeledOut is counted by WriterPool.write when the sink forwards the clip.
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
            if (stats != null && pass == 0) {
                stats.clipsUnique.incrementAndGet();
                switch (clip.category()) {
                    case BREEDER -> stats.breederClips.incrementAndGet();
                    case SURVIVAL -> stats.survivalClips.incrementAndGet();
                    case EARLY -> stats.earlyClips.incrementAndGet();
                    default -> {}
                }
            }
            int extra = extraPassesForOrdinal(clip, ordinal);
            if (extra > 0) hadExtra = true;
            // extra is the number of extra passes (0..2): pass 1 owns clips with extra >= 1,
            // pass 2 owns clips with extra >= 2.
            if (pass == 0 || pass <= extra) {
                sink.accept(clip);
            }
        }

        private int extraPassesForOrdinal(Clip clip, long ordinal) {
            return extraPasses(clip, isVal, seed, ordinal);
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
            resetFloor();
        }

        private void resetFloor() {
            floorMaxBreeders = 0;
            firstBreederSighting = null;
            guard2Cooldown = 0;
            prevGuard3 = false;
            disengageTailRemaining = 0;
            warmup.clear();
            recentNonTactical.clear();
        }

        private PackInfo packFor(Snapshot s) {
            int invSig = panelHash(s, Snapshot.INVEN);
            int eqSig = panelHash(s, Snapshot.EQUIP);
            int spSig = panelHash(s, Snapshot.SPELLS);
            int statusSig = s.row(Snapshot.ROWS - 1).hashCode();
            statusSig = 31 * statusSig + s.stat(Snapshot.FOOD);
            statusSig = 31 * statusSig + s.stat(Snapshot.CSP);
            statusSig = 31 * statusSig + s.stat(Snapshot.MSP);
            statusSig = 31 * statusSig + s.stat(Snapshot.CLASS);
            if (cachedPack != null && invSig == cachedInvSig && eqSig == cachedEqSig
                    && spSig == cachedSpSig && statusSig == cachedStatusSig) {
                return cachedPack;
            }
            cachedPack = PackInfo.fromSnapshot(s);
            cachedInvSig = invSig;
            cachedEqSig = eqSig;
            cachedSpSig = spSig;
            cachedStatusSig = statusSig;
            return cachedPack;
        }

        /** Pack only when the frame might be a survival-recovery candidate (hungry/poisoned). */
        private PackInfo packIfHungryOrPoisoned(Snapshot s) {
            if (s.stat(Snapshot.FOOD) >= 2000 && !s.row(Snapshot.ROWS - 1).contains("Poisoned")) return null;
            return packFor(s);
        }

        private static int panelHash(Snapshot s, int panel) {
            int h = 1;
            for (int i = 0; i < Snapshot.CELLS; i++) {
                h = 31 * h + s.panelCharAt(panel, i % Snapshot.COLS, i / Snapshot.COLS);
            }
            return h;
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
            if (s.row(Snapshot.ROWS - 1).contains("Poisoned") || br.losPoisonBreeder()) anyPoisoned = true;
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
        private final Path out;
        private final int numShards;
        private final TraceWriter[] trainWriters;
        private final TraceWriter[] valWriters;
        private final AtomicLong[] trainLives;
        private final AtomicLong[] valLives;

        WriterPool(Path out, int numShards) throws IOException {
            this.out = out;
            this.numShards = numShards;
            this.trainWriters = new TraceWriter[numShards];
            this.valWriters = new TraceWriter[numShards];
            this.trainLives = new AtomicLong[numShards];
            this.valLives = new AtomicLong[numShards];
            for (int i = 0; i < numShards; i++) {
                trainLives[i] = new AtomicLong();
                valLives[i] = new AtomicLong();
            }
            Files.createDirectories(out.resolve("val"));
        }

        int numShards() { return numShards; }

        record Writer(boolean isVal, int shard) {}

        synchronized TraceWriter writerFor(Writer w) throws IOException {
            TraceWriter tw = w.isVal() ? valWriters[w.shard()] : trainWriters[w.shard()];
            if (tw == null) {
                Path dir = w.isVal() ? out.resolve("val") : out;
                tw = new TraceWriter(dir.resolve(String.format("worker-%02d.btr.zst", w.shard())));
                if (w.isVal()) valWriters[w.shard()] = tw; else trainWriters[w.shard()] = tw;
            }
            return tw;
        }

        /** Writes one clip with a fresh synthetic life id and an OUT_SEQ_GAP before it. */
        void write(Writer w, Clip clip, Stats stats) throws IOException {
            synchronized (this) {
                TraceWriter tw = writerFor(w);
                long life = (w.isVal() ? valLives[w.shard()] : trainLives[w.shard()]).incrementAndGet();
                synchronized (tw) {
                    tw.advanceSeq(OUT_SEQ_GAP);
                    for (Entry e : clip.entries()) {
                        if (e.labeled()) {
                            tw.write(life, e.record().snapshot(), e.record().keys(),
                                    e.record().queuedDirection(), e.record().packedPanelOffset());
                            if (stats != null) stats.labeledOut.incrementAndGet();
                        } else {
                            tw.writeContext(life, e.record().snapshot(), e.record().packedPanelOffset());
                            if (stats != null) stats.contextOut.incrementAndGet();
                        }
                    }
                }
                if (stats != null) stats.clipsWritten.incrementAndGet();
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
