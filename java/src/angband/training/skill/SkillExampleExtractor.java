package angband.training.skill;

import angband.training.AngbandEnv.PanelOffset;
import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.TraceReader;
import angband.training.bc.BatchLoader;
import angband.training.bc.BcPlay;
import angband.training.bc.LifeIndex;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.items.ItemActions;
import angband.training.nav.FloorMemory;
import angband.training.nav.FloorSummary;
import angband.training.nav.GridPos;
import angband.training.nav.NavContext;
import angband.training.nav.NavExecutor;
import angband.training.nav.NavSkill;
import angband.training.nav.NavStep;
import angband.training.nav.PackInfo;
import angband.training.store.StoreScreen;
import angband.training.store.TownMemory;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.zip.GZIPInputStream;
import java.util.zip.GZIPOutputStream;

/**
 * Borg-agnostic hindsight trajectory segmenter: streams {@code BTRC v3} traces through
 * {@link FloorMemory} + {@link TownMemory} + {@link PackInfo} to emit causally legal
 * {@code (feats, raceId, classId, legalMask, label)} supervision pairs into {@code .skil.gz} files
 * for {@link SkillTrain}.
 *
 * <p>Key invariants:
 * <ul>
 *   <li><b>Quality gating &amp; death-tail trimming:</b> uses cached {@link LifeIndex} sidecars to
 *       fast-skip lives below {@code --min-life-depth} (default 5) and drops the terminal
 *       {@code --death-tail} records (default 50) of every life.</li>
 *   <li><b>Strict causal legality:</b> every emitted example satisfies
 *       {@code ((legalMaskBits >>> label) & 1) != 0} (e.g., walking toward unseen {@code >} stairs
 *       is labeled {@code EXPLORE} until {@code >} enters {@link FloorMemory}, at which point a
 *       decision boundary flips to {@code GOTO_DOWN_STAIRS}).</li>
 *   <li><b>Commit-point geometric check:</b> long chains that explore away from a known stair/shop
 *       before later turning back to use it are labeled {@code EXPLORE} until the Borg commits to
 *       the stair/shop, preventing premature-dive label pollution.</li>
 *   <li><b>No {@code TACTICAL} walk leakage:</b> {@code legalMask[TACTICAL] = false} on all
 *       extracted safe-navigation examples; {@link NavExecutor} handles 100% of combat/panic
 *       interrupts at runtime.</li>
 * </ul>
 *
 * <p>Usage: SkillExampleExtractor [options] &lt;trace files or dirs&gt;...
 */
public final class SkillExampleExtractor {

    public static final int MAGIC = 0x534B494C; // "SKIL"
    public static final int VERSION = 1;

    private static final int ACT_SKIP = 0;
    private static final int ACT_MOVE = 1;
    private static final int ACT_OPEN_DOOR = 2;
    private static final int ACT_DESCEND = 3;
    private static final int ACT_ASCEND = 4;
    private static final int ACT_REST = 5;
    private static final int ACT_SEARCH = 6;
    private static final int ACT_PICKUP = 7;
    private static final int ACT_OTHER = 8;

    private static final int WRITE_BATCH = 512;
    private static final int MAX_FLOOR_BUFFER = 6000;
    private static final int FLOOR_OVERLAP_KEEP = 250;
    private static final int[] EMPTY_INTS = new int[0];

    /** One serialized hindsight skill supervision example. */
    public record SkillExample(float[] feats, int raceId, int classId, int legalMaskBits, int label) {
        public boolean isLabelLegal() {
            return label >= 0 && label < NavSkill.NUM_SKILLS && ((legalMaskBits >>> label) & 1) != 0;
        }
    }

    /** Lightweight per-step replay summary (retains no 28 KB Snapshot reference). */
    static final class StepFrame {
        final int depth;
        final int chartEpoch;
        final int turn;
        final int au;
        final int playerX;
        final int playerY;
        final int exploredTiles;
        final int frontierTiles;
        final int distUpStairs;
        final int distDownStairs;
        final int distNearestLoot;
        final int[] distTownShops; // length 7 when depth == 0, else null
        final boolean standingOnUpStairs;
        final boolean standingOnDownStairs;
        final int invSignature;
        final int storeType;
        final boolean isHome;
        final boolean isSafeNavMove;
        final boolean isCandidate;
        final int actionKind;
        final float[] feats;
        final int raceId;
        final int classId;
        final int legalMaskBits;
        final int[] rememberedLootPacked;

        StepFrame(int depth, int chartEpoch, int turn, int au,
                  int playerX, int playerY, int exploredTiles, int frontierTiles,
                  int distUpStairs, int distDownStairs, int distNearestLoot, int[] distTownShops,
                  boolean standingOnUpStairs, boolean standingOnDownStairs, int invSignature,
                  int storeType, boolean isHome, boolean isSafeNavMove, boolean isCandidate, int actionKind,
                  float[] feats, int raceId, int classId, int legalMaskBits, int[] rememberedLootPacked) {
            this.depth = depth;
            this.chartEpoch = chartEpoch;
            this.turn = turn;
            this.au = au;
            this.playerX = playerX;
            this.playerY = playerY;
            this.exploredTiles = exploredTiles;
            this.frontierTiles = frontierTiles;
            this.distUpStairs = distUpStairs;
            this.distDownStairs = distDownStairs;
            this.distNearestLoot = distNearestLoot;
            this.distTownShops = distTownShops;
            this.standingOnUpStairs = standingOnUpStairs;
            this.standingOnDownStairs = standingOnDownStairs;
            this.invSignature = invSignature;
            this.storeType = storeType;
            this.isHome = isHome;
            this.isSafeNavMove = isSafeNavMove;
            this.isCandidate = isCandidate;
            this.actionKind = actionKind;
            this.feats = feats;
            this.raceId = raceId;
            this.classId = classId;
            this.legalMaskBits = legalMaskBits;
            this.rememberedLootPacked = rememberedLootPacked;
        }
    }

    /** Aggregated extraction diagnostics. */
    public static final class ExtractionStats {
        public long livesScanned;
        public long livesQualified;
        public long recordsRead;
        public long recordsSkipped;
        public long candidateFrames;
        public long singleChoiceSkipped;
        public long oscillationChainsDropped;
        public final long[] skillCounts = new long[NavSkill.NUM_SKILLS];

        public synchronized void add(ExtractionStats o) {
            livesScanned += o.livesScanned;
            livesQualified += o.livesQualified;
            recordsRead += o.recordsRead;
            recordsSkipped += o.recordsSkipped;
            candidateFrames += o.candidateFrames;
            singleChoiceSkipped += o.singleChoiceSkipped;
            oscillationChainsDropped += o.oscillationChainsDropped;
            for (int i = 0; i < NavSkill.NUM_SKILLS; i++) {
                skillCounts[i] += o.skillCounts[i];
            }
        }

        public long totalExamples() {
            long s = 0;
            for (long c : skillCounts) s += c;
            return s;
        }
    }

    private static void usage() {
        System.err.println("""
                usage: SkillExampleExtractor [options] <trace files or dirs>...
                  --out DIR             output dir (writes train.skil.gz & val.skil.gz; default runs/skill-data-v1)
                  --min-life-depth D    minimum life maxDepth to include (default 5)
                  --death-tail N        records trimmed from end of each life (default 50)
                  --horizon H           max hindsight lookahead steps along chain (default 200)
                  --stride S            waypoint emission stride inside long chains (default 8)
                  --val-percent P       files held out for validation (default 10)
                  --files N             limit total trace files scanned (default all)
                  --threads T           worker threads (default 8)
                """);
        System.exit(2);
    }

    public static void main(String[] args) throws Exception {
        Path out = Path.of("runs/skill-data-v1");
        int minLifeDepth = 5;
        int deathTail = 50;
        int horizon = 200;
        int stride = 8;
        int valPercent = 10;
        int maxFiles = Integer.MAX_VALUE;
        int threads = 8;
        List<Path> roots = new ArrayList<>();
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--out" -> out = Path.of(args[++i]);
                case "--min-life-depth" -> minLifeDepth = Integer.parseInt(args[++i]);
                case "--death-tail" -> deathTail = Integer.parseInt(args[++i]);
                case "--horizon" -> horizon = Integer.parseInt(args[++i]);
                case "--stride" -> stride = Integer.parseInt(args[++i]);
                case "--val-percent" -> valPercent = Integer.parseInt(args[++i]);
                case "--files" -> maxFiles = Integer.parseInt(args[++i]);
                case "--threads" -> threads = Integer.parseInt(args[++i]);
                case "-h", "--help" -> usage();
                default -> {
                    if (args[i].startsWith("--")) usage();
                    roots.add(Path.of(args[i]));
                }
            }
        }
        if (roots.isEmpty()) usage();

        List<Path> all = BatchLoader.findTraces(roots);
        if (all.size() > maxFiles) all = new ArrayList<>(all.subList(0, maxFiles));
        List<Path> trainFiles = BatchLoader.split(all, false, valPercent);
        List<Path> valFiles = BatchLoader.split(all, true, valPercent);
        if (valFiles.isEmpty() && trainFiles.size() > 1) {
            valFiles = List.of(trainFiles.remove(trainFiles.size() - 1));
        }

        // Pre-warm singletons and cached LifeIndex sidecars before spawning workers.
        GearCatalog.get();
        LifeIndex.loadAll(all);
        Files.createDirectories(out);

        System.out.printf("extracting hindsight skill examples from %d train + %d val files "
                        + "(minLifeDepth=%d, deathTail=%d, horizon=%d, stride=%d, threads=%d)...%n",
                trainFiles.size(), valFiles.size(), minLifeDepth, deathTail, horizon, stride, threads);
        long t0 = System.nanoTime();
        ExtractionStats trStats = extractSplit(trainFiles, out.resolve("train.skil.gz"),
                minLifeDepth, deathTail, horizon, stride, threads, "train");
        ExtractionStats valStats = extractSplit(valFiles, out.resolve("val.skil.gz"),
                minLifeDepth, deathTail, horizon, stride, threads, "val");
        System.out.printf("done in %.1fs (total train=%,d, val=%,d)%n",
                (System.nanoTime() - t0) / 1e9, trStats.totalExamples(), valStats.totalExamples());
    }

    @FunctionalInterface
    private interface ExampleSink {
        void writeBatch(List<SkillExample> batch) throws IOException;
    }

    private static ExtractionStats extractSplit(List<Path> files, Path dest,
            int minLifeDepth, int deathTail, int horizon, int stride, int threads, String label) throws Exception {
        Path tmp = dest.resolveSibling(dest.getFileName() + ".tmp");
        int nWorkers = Math.max(1, Math.min(threads, Math.max(1, files.size())));
        ExecutorService pool = Executors.newFixedThreadPool(nWorkers);
        AtomicInteger done = new AtomicInteger();
        ExtractionStats totalStats = new ExtractionStats();
        boolean ok = false;
        try {
            try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(
                    new GZIPOutputStream(Files.newOutputStream(tmp), 65536), 65536))) {
                writeHeader(out);
                ExampleSink sink = batch -> {
                    synchronized (out) {
                        for (SkillExample ex : batch) {
                            writeExample(out, ex);
                        }
                    }
                };
                List<Future<ExtractionStats>> futures = new ArrayList<>(files.size());
                for (Path f : files) {
                    futures.add(pool.submit(() -> {
                        ExtractionStats st = extractFile(f, minLifeDepth, deathTail, horizon, stride, sink);
                        int n = done.incrementAndGet();
                        if (files.size() <= 10 || n % 5 == 0 || n == files.size()) {
                            System.err.printf("  [%s] %d/%d files (recs=%,d, ex=%,d)...%n",
                                    label, n, files.size(), st.recordsRead, st.totalExamples());
                        }
                        return st;
                    }));
                }
                for (Future<ExtractionStats> fut : futures) {
                    totalStats.add(fut.get());
                }
            }
            Files.move(tmp, dest, StandardCopyOption.REPLACE_EXISTING);
            ok = true;
        } finally {
            pool.shutdownNow();
            if (!ok) Files.deleteIfExists(tmp);
        }
        printSplitSummary(label, dest, totalStats);
        return totalStats;
    }

    private static void printSplitSummary(String label, Path dest, ExtractionStats st) {
        long tot = st.totalExamples();
        System.out.printf("%s: %,d examples -> %s (lives %,d/%,d qualified, recs read %,d, skipped %,d, "
                        + "candidates %,d, 1-choice skipped %,d, osc chains dropped %,d)%n",
                label, tot, dest, st.livesQualified, st.livesScanned, st.recordsRead, st.recordsSkipped,
                st.candidateFrames, st.singleChoiceSkipped, st.oscillationChainsDropped);
        for (NavSkill sk : NavSkill.values()) {
            long c = st.skillCounts[sk.ordinal()];
            if (c > 0) {
                System.out.printf("  %-20s %,9d  (%5.2f%%)%n", sk.name(), c, 100.0 * c / Math.max(1L, tot));
            }
        }
    }

    private static ExtractionStats extractFile(Path file, int minLifeDepth, int deathTail,
            int horizon, int stride, ExampleSink sink) throws IOException {
        ExtractionStats stats = new ExtractionStats();
        List<LifeIndex.Entry> lives = LifeIndex.loadOrBuild(file);
        if (lives.isEmpty()) return stats;

        List<SkillExample> writeBuf = new ArrayList<>(WRITE_BATCH);
        TraceReader tr;
        try {
            tr = new TraceReader(file);
        } catch (IOException e) {
            System.err.println("warning: error opening " + file + ": " + e.getMessage());
            return stats;
        }
        try (tr) {
            for (LifeIndex.Entry entry : lives) {
                stats.livesScanned++;
                long totalRecs = entry.records();
                if (entry.maxDepth() < minLifeDepth || totalRecs <= deathTail + 2L) {
                    long skipped = tr.skipRecords(totalRecs);
                    stats.recordsSkipped += skipped;
                    if (skipped < totalRecs) break;
                    continue;
                }
                stats.livesQualified++;
                long usable = totalRecs - deathTail;
                LifeReplayState state = new LifeReplayState();
                boolean eof = false;
                for (long r = 0; r < usable; r++) {
                    TraceReader.Record rec;
                    try {
                        rec = tr.next();
                    } catch (IOException e) {
                        System.err.println("warning: error reading " + file + ": " + e.getMessage());
                        eof = true;
                        break;
                    }
                    if (rec == null) {
                        eof = true;
                        break;
                    }
                    stats.recordsRead++;
                    state.ingest(rec, horizon, stride, writeBuf, stats, sink);
                }
                state.flushAll(-1, horizon, stride, writeBuf, stats, sink);
                if (!eof && deathTail > 0) {
                    long skipped = tr.skipRecords(deathTail);
                    stats.recordsSkipped += skipped;
                    if (skipped < deathTail) break;
                }
                if (eof) break;
            }
        }
        if (!writeBuf.isEmpty()) {
            sink.writeBatch(writeBuf);
            writeBuf.clear();
        }
        return stats;
    }

    /**
     * In-memory convenience entrypoint for unit tests: replays a sequence of records from a single
     * life through the exact same {@link FloorMemory} + hindsight segmenter pipeline.
     */
    public static List<SkillExample> extractFromRecords(List<TraceReader.Record> records,
            int deathTail, int horizon, int stride, ExtractionStats statsOut) {
        ExtractionStats stats = statsOut != null ? statsOut : new ExtractionStats();
        List<SkillExample> out = new ArrayList<>();
        int usable = Math.max(0, records.size() - Math.max(0, deathTail));
        LifeReplayState state = new LifeReplayState();
        try {
            ExampleSink noopSink = batch -> {};
            for (int i = 0; i < usable; i++) {
                stats.recordsRead++;
                state.ingest(records.get(i), horizon, stride, out, stats, noopSink);
            }
            state.flushAll(-1, horizon, stride, out, stats, noopSink);
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
        return out;
    }

    // =========================================================================
    // Per-Life Sequential Replay & Floor Buffering
    // =========================================================================

    private static final class LifeReplayState {
        final FloorMemory floor = new FloorMemory();
        final TownMemory townMemory = new TownMemory();
        final List<StepFrame> floorFrames = new ArrayList<>(512);
        final int[] storeVisitsThisTrip = new int[StoreScreen.NUM_STORES];
        final float[] lastSidebarStats = new float[5];

        boolean hasSidebarStats = false;
        boolean hasPrevState = false;
        int curFloorDepth = -1;
        int prevChp = Integer.MIN_VALUE;
        int prevTurn = Integer.MIN_VALUE;
        int visitedStoresMask = 0;
        int townActions = 0;
        int activeStoreType = -1;
        int goldBeforeStore = 0;
        int lastRestTurn = Integer.MIN_VALUE;
        int lastRestAction = Integer.MIN_VALUE;
        int actionCounter = 0;

        // Strided BFS/encoding state: skip redundant full-floor Dijkstra on interior corridor walks
        // when no new stair, store, or loot entered FloorMemory.
        boolean prevWasSafeMove = false;
        int stepsSinceLastEval = 0;
        int prevFeatureEpoch = -1;
        int prevInvSig = 0;
        int prevAu = 0;

        // Per-life caches to avoid re-running regex item/gear/spell parsing on unchanged panels.
        private PackInfo cachedPack = null;
        private int cachedPackInvSig = 0, cachedPackEqSig = 0, cachedPackSpSig = 0, cachedPackStatusSig = 0;
        private SkillFeatureEncoder.EquipCombatStats cachedEquipStats = null;
        private int cachedEquipEqSig = 0, cachedEquipMetaSig = 0;

        void ingest(TraceReader.Record rec, int horizon, int stride,
                List<SkillExample> outBuf, ExtractionStats stats, ExampleSink sink) throws IOException {
            Snapshot snap = rec.snapshot();
            int[] keys = rec.keys();
            int depth = snap.stat(Snapshot.DEPTH);
            int turn = snap.stat(Snapshot.TURN);
            int chp = snap.stat(Snapshot.CHP);
            int mhp = snap.stat(Snapshot.MHP);
            int au = snap.stat(Snapshot.AU);

            // Detect depth transition and segment completed floor before updating FloorMemory for new floor.
            if (curFloorDepth >= 0 && depth != curFloorDepth) {
                flushAll(depth, horizon, stride, outBuf, stats, sink);
                lastRestTurn = Integer.MIN_VALUE;
                lastRestAction = Integer.MIN_VALUE;
                prevWasSafeMove = false;
                stepsSinceLastEval = 0;
                prevFeatureEpoch = -1;
            }
            curFloorDepth = depth;
            actionCounter++;

            // Track town trip state identically to BcPlay + NavExecutor.
            townMemory.onDepth(depth);
            if (depth > 0) {
                visitedStoresMask = 0;
                Arrays.fill(storeVisitsThisTrip, 0);
                townActions = 0;
                activeStoreType = -1;
            }

            if (snap.row(8).startsWith("STR:")) {
                CharContext parsed = GearCatalog.parseCharContext(snap);
                lastSidebarStats[0] = parsed.str();
                lastSidebarStats[1] = parsed.intel();
                lastSidebarStats[2] = parsed.wis();
                lastSidebarStats[3] = parsed.dex();
                lastSidebarStats[4] = parsed.con();
                hasSidebarStats = true;
            }

            int storeType = StoreScreen.parseStoreType(snap);
            boolean isHome = BcPlay.isHome(snap);
            if (storeType >= 0) {
                if (activeStoreType != storeType) {
                    if (activeStoreType >= 0) {
                        recordStoreExit(activeStoreType, goldBeforeStore, au);
                    }
                    activeStoreType = storeType;
                    goldBeforeStore = au;
                }
                StoreScreen parsedStore = StoreScreen.parse(snap);
                if (parsedStore != null) {
                    townMemory.recordStoreObservation(parsedStore, turn);
                }
            } else if (activeStoreType >= 0) {
                recordStoreExit(activeStoreType, goldBeforeStore, au);
                activeStoreType = -1;
            }

            PanelOffset panel = rec.hasPanelOffset()
                    ? new PanelOffset(true, rec.panelOffsetX(), rec.panelOffsetY())
                    : PanelOffset.INVALID;
            floor.update(rec.life(), snap, panel);

            int actKind = classifyKeys(keys);
            if (actKind == ACT_SEARCH && floor.hasPlayerPos()) {
                floor.recordSearchAtPlayer();
            }

            if (depth == 0 && storeType < 0 && !isHome && floor.isMapVisible()) {
                townActions++;
            }

            boolean hpDropped = hasPrevState && chp < prevChp;
            boolean unseenMsg = NavExecutor.hasUnseenThreatMessage(snap);

            boolean isSafeNavMove = false;
            boolean isCandidate = false;
            float[] feats = null;
            int raceId = 0;
            int classId = 0;
            int legalMaskBits = 0;
            int[] lootPacked = EMPTY_INTS;
            int exploredTiles = floor.exploredTileCount();
            int frontierTiles = 0;
            int distUp = -1;
            int distDown = -1;
            int distLoot = -1;
            int[] distShops = null;
            boolean onUp = false;
            boolean onDown = false;
            int px = floor.hasPlayerPos() ? floor.playerX() : -1;
            int py = floor.hasPlayerPos() ? floor.playerY() : -1;
            int invSig = invenSignature(snap);
            int curFeatEpoch = floor.featureChangeEpoch();

            if (!snap.isDead()
                    && storeType < 0
                    && !isHome
                    && floor.isMapVisible()
                    && floor.hasPlayerPos()) {
                byte playerTerrain = floor.terrainAt(px, py);
                onUp = playerTerrain == angband.training.nav.FloorTile.STAIR_UP;
                onDown = playerTerrain == angband.training.nav.FloorTile.STAIR_DOWN;

                boolean basicSafe = ItemActions.waitsForCommand(snap)
                        && !ItemActions.inStore(snap)
                        && !BcPlay.isFloorListOverlay(snap)
                        && !hpDropped
                        && !unseenMsg
                        && actKind != ACT_SKIP;

                if (basicSafe) {
                    boolean fastSafe;
                    if (depth > 0) {
                        fastSafe = floor.visibleMonsterCount() == 0 && !BcPlay.hasVisibleMonsters(snap);
                    } else {
                        boolean townLowHp = mhp > 0 && chp * 2 < mhp;
                        fastSafe = !townLowHp
                                && !NavExecutor.hasAdjacentAggressiveTownEnemy(snap, floor, floor.playerPos());
                    }

                    if (fastSafe) {
                        int eqSig = panelSignature(snap, Snapshot.EQUIP, 0, 12);
                        int spSig = panelSignature(snap, Snapshot.SPELLS, 0, Snapshot.ROWS);
                        PackInfo pack = getOrParsePack(snap, invSig, eqSig, spSig);

                        boolean noThreat = (depth > 0)
                                ? !NavExecutor.needsAcuteSelfCareHandoff(snap, pack)
                                : !pack.anyBadStatus();

                        if (noThreat) {
                            isSafeNavMove = (actKind == ACT_MOVE || actKind == ACT_OPEN_DOOR);
                            int effStride = (depth == 0) ? Math.min(stride, 6)
                                    : (depth > 25 ? stride * 2 : stride);
                            boolean interiorCorridorSkip = actKind == ACT_MOVE
                                    && prevWasSafeMove
                                    && curFeatEpoch == prevFeatureEpoch
                                    && !onUp && !onDown
                                    && invSig == prevInvSig
                                    && au == prevAu
                                    && stepsSinceLastEval < effStride;

                            if (interiorCorridorSkip) {
                                stepsSinceLastEval++;
                            } else {
                                FloorSummary summary = floor.summary(true);
                                exploredTiles = summary.exploredTiles();
                                frontierTiles = summary.frontierTiles();
                                distUp = summary.distUpStairs();
                                distDown = summary.distDownStairs();
                                distLoot = summary.distNearestLoot();
                                onUp = distUp == 0;
                                onDown = distDown == 0;

                                boolean restOnCooldown = (lastRestTurn != Integer.MIN_VALUE
                                        && (turn - lastRestTurn) < NavExecutor.REST_COOLDOWN_TURNS)
                                        || (lastRestAction != Integer.MIN_VALUE
                                        && (actionCounter - lastRestAction) < NavExecutor.REST_COOLDOWN_ACTIONS);
                                boolean restEligible = NavExecutor.isRestEligible(snap, pack);
                                int searchesThisFloor = floor.totalSearchesOnFloor();

                                boolean[] legal = new boolean[NavSkill.NUM_SKILLS];
                                // TACTICAL is intentionally false during safe navigation skill supervision.
                                legal[NavSkill.TACTICAL.ordinal()] = false;
                                legal[NavSkill.EXPLORE.ordinal()] = frontierTiles > 0;
                                legal[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = distDown >= 0;
                                legal[NavSkill.GOTO_UP_STAIRS.ordinal()] = depth > 0 && distUp >= 0;
                                legal[NavSkill.STAGE_AT_UP_STAIRS.ordinal()] = depth > 0 && distUp > 0;
                                legal[NavSkill.FETCH_LOOT.ordinal()] = depth > 0 && distLoot >= 0;
                                legal[NavSkill.SAFE_REST.ordinal()] = depth > 0 && restEligible && !restOnCooldown;
                                if (depth > 0 && (frontierTiles == 0 || actKind == ACT_SEARCH)
                                        && searchesThisFloor < NavExecutor.MAX_SEARCHES_PER_FLOOR) {
                                    legal[NavSkill.SEARCH_DEAD_END.ordinal()] = floor.routeToDeadEndSearch(
                                            NavExecutor.MAX_SEARCHES_PER_TILE, true).isFound();
                                }
                                if (depth == 0) {
                                    distShops = new int[StoreScreen.NUM_STORES];
                                    for (int st = 0; st < StoreScreen.NUM_STORES; st++) {
                                        if (((summary.knownShopsMask() >>> st) & 1) != 0) {
                                            NavStep shopStep = floor.routeToTownStore(st, true);
                                            legal[NavSkill.townShop(st).ordinal()] = shopStep.isFound();
                                            distShops[st] = shopStep.isFound() ? shopStep.distance() : -1;
                                        } else {
                                            distShops[st] = -1;
                                        }
                                    }
                                }

                                legalMaskBits = SkillFeatureEncoder.packLegalMask(legal);
                                if (legalMaskBits != 0) {
                                    CharContext cc = buildCharContext(snap);
                                    SkillFeatureEncoder.EquipCombatStats eqStats = getOrParseEquipStats(snap, cc, eqSig);
                                    boolean blockDive = depth == 0 && townActions < 80 && au >= 6
                                            && pack.needsTownSupplies();
                                    NavContext ctx = new NavContext(
                                            snap, floor, summary, townMemory, cc, pack, legal,
                                            actionCounter, townActions, 0, false, true, blockDive,
                                            visitedStoresMask, 0, searchesThisFloor, restEligible, restOnCooldown,
                                            distLoot);
                                    SkillFeatureEncoder.EncodedInput enc = SkillFeatureEncoder.encode(ctx, legal, eqStats);
                                    feats = enc.feats();
                                    raceId = enc.raceId();
                                    classId = enc.classId();
                                    if (depth > 0 && summary.reachableLoot() > 0) {
                                        lootPacked = floor.rememberedLootPacked();
                                    }
                                    isCandidate = true;
                                    stats.candidateFrames++;
                                }
                                stepsSinceLastEval = 1;
                            }
                        }
                    }
                }
            }

            // Post-action: remember a close-door so subsequent frames' BFS/features
            // see the same quarantine as live BcPlay (after this frame's encoding).
            int closeDir = FloorMemory.extractCloseDoorDir(snap, keys, rec.queuedDirection());
            if (closeDir != 0) {
                floor.recordCloseDoor(closeDir);
            }

            if (actKind == ACT_REST) {
                lastRestTurn = turn;
                lastRestAction = actionCounter;
            }
            if (actKind != ACT_SKIP) {
                prevWasSafeMove = isSafeNavMove;
            }
            prevFeatureEpoch = curFeatEpoch;
            prevInvSig = invSig;
            prevAu = au;

            floorFrames.add(new StepFrame(
                    depth, floor.chartEpoch(), turn, au,
                    px, py, exploredTiles, frontierTiles,
                    distUp, distDown, distLoot, distShops,
                    onUp, onDown, invSig,
                    storeType, isHome, isSafeNavMove, isCandidate, actKind,
                    feats, raceId, classId, legalMaskBits, lootPacked));

            hasPrevState = true;
            prevChp = chp;
            prevTurn = turn;

            // Bound memory on marathon floors by segmenting prefix with lookahead overlap.
            if (floorFrames.size() >= MAX_FLOOR_BUFFER) {
                int cut = floorFrames.size() - FLOOR_OVERLAP_KEEP;
                segmentRange(floorFrames, 0, cut, -1, horizon, stride, outBuf, stats);
                if (outBuf.size() >= WRITE_BATCH) {
                    sink.writeBatch(outBuf);
                    outBuf.clear();
                }
                floorFrames.subList(0, cut).clear();
            }
        }

        void flushAll(int nextDepthAfter, int horizon, int stride,
                List<SkillExample> outBuf, ExtractionStats stats, ExampleSink sink) throws IOException {
            if (!floorFrames.isEmpty()) {
                segmentRange(floorFrames, 0, floorFrames.size(), nextDepthAfter, horizon, stride, outBuf, stats);
                floorFrames.clear();
                if (outBuf.size() >= WRITE_BATCH) {
                    sink.writeBatch(outBuf);
                    outBuf.clear();
                }
            }
        }

        private void recordStoreExit(int storeType, int goldBefore, int goldAfter) {
            if (storeType < 0 || storeType >= StoreScreen.NUM_STORES) return;
            visitedStoresMask |= (1 << storeType);
            storeVisitsThisTrip[storeType]++;
            if (goldAfter > goldBefore) {
                int[] spendStores = {
                        StoreScreen.STORE_GENERAL,
                        StoreScreen.STORE_BOOK,
                        StoreScreen.STORE_ALCHEMY,
                        StoreScreen.STORE_MAGIC
                };
                for (int st : spendStores) {
                    if (st != storeType && storeVisitsThisTrip[st] < 2) {
                        visitedStoresMask &= ~(1 << st);
                    }
                }
            }
        }

        private PackInfo getOrParsePack(Snapshot s, int invSig, int eqSig, int spSig) {
            int food = s.stat(Snapshot.FOOD);
            int statusSig = s.row(Snapshot.ROWS - 1).hashCode();
            statusSig = 31 * statusSig + (food > 0 && food < 2000 ? 1 : 0);
            statusSig = 31 * statusSig + s.stat(Snapshot.CSP);
            statusSig = 31 * statusSig + s.stat(Snapshot.MSP);
            statusSig = 31 * statusSig + s.stat(Snapshot.CLASS);
            statusSig = 31 * statusSig + s.row(14).hashCode(); // Cur AC sidebar row
            if (cachedPack != null
                    && invSig == cachedPackInvSig
                    && eqSig == cachedPackEqSig
                    && spSig == cachedPackSpSig
                    && statusSig == cachedPackStatusSig) {
                return cachedPack;
            }
            cachedPack = PackInfo.fromSnapshot(s);
            cachedPackInvSig = invSig;
            cachedPackEqSig = eqSig;
            cachedPackSpSig = spSig;
            cachedPackStatusSig = statusSig;
            return cachedPack;
        }

        private SkillFeatureEncoder.EquipCombatStats getOrParseEquipStats(Snapshot s, CharContext cc, int eqSig) {
            int metaSig = (cc.race() << 16) ^ (cc.cls() << 8) ^ cc.clvl();
            if (cachedEquipStats != null && eqSig == cachedEquipEqSig && metaSig == cachedEquipMetaSig) {
                return cachedEquipStats;
            }
            cachedEquipStats = SkillFeatureEncoder.EquipCombatStats.fromSnapshot(s, cc);
            cachedEquipEqSig = eqSig;
            cachedEquipMetaSig = metaSig;
            return cachedEquipStats;
        }

        private CharContext buildCharContext(Snapshot s) {
            CharContext cc = GearCatalog.parseCharContext(s);
            if (!cc.hasSidebarStats() && hasSidebarStats) {
                return new CharContext(
                        cc.race(), cc.cls(), cc.clvl(), cc.depth(), cc.maxDepth(),
                        cc.mhp(), cc.msp(), cc.au(), cc.caster(),
                        lastSidebarStats[0], lastSidebarStats[1], lastSidebarStats[2],
                        lastSidebarStats[3], lastSidebarStats[4], true, cc.burdenLb(), cc.ammoMask());
            }
            return cc;
        }
    }

    // =========================================================================
    // Borg-Agnostic Hindsight Trajectory Segmenter
    // =========================================================================

    static void segmentRange(List<StepFrame> frames, int startIdx, int emitLimit, int nextDepthAfter,
            int horizon, int stride, List<SkillExample> out, ExtractionStats stats) {
        int n = frames.size();
        if (n == 0 || emitLimit <= startIdx) return;

        for (int i = startIdx; i < emitLimit; i++) {
            StepFrame f = frames.get(i);
            int kind = f.actionKind;

            // 1. Immediate 1-step skill commands (>, <, R, s)
            if (kind == ACT_DESCEND || kind == ACT_ASCEND || kind == ACT_REST || kind == ACT_SEARCH) {
                if (!f.isCandidate) continue;
                NavSkill sk = switch (kind) {
                    case ACT_DESCEND -> NavSkill.GOTO_DOWN_STAIRS;
                    case ACT_ASCEND -> NavSkill.GOTO_UP_STAIRS;
                    case ACT_REST -> NavSkill.SAFE_REST;
                    case ACT_SEARCH -> NavSkill.SEARCH_DEAD_END;
                    default -> null;
                };
                if (sk != null && isLegal(f.legalMaskBits, sk)) {
                    if (Integer.bitCount(f.legalMaskBits) < 2) {
                        stats.singleChoiceSkipped++;
                    } else {
                        emit(f, sk, out, stats);
                    }
                }
                continue;
            }

            // 2. Contiguous movement / door navigation chain
            if (kind != ACT_MOVE && kind != ACT_OPEN_DOOR) {
                continue;
            }

            int cStart = i;
            int cEnd = i;
            int baseEpoch = f.chartEpoch;
            int depth = f.depth;
            while (cEnd + 1 < n) {
                StepFrame next = frames.get(cEnd + 1);
                if (next.depth != depth || next.chartEpoch != baseEpoch) break;
                if (next.storeType >= 0 || next.isHome) break;
                if (next.actionKind == ACT_SKIP) {
                    cEnd++;
                    continue;
                }
                if ((next.actionKind == ACT_MOVE || next.actionKind == ACT_OPEN_DOOR) && next.isSafeNavMove) {
                    cEnd++;
                    continue;
                }
                break;
            }

            int termIdx = cEnd + 1;
            int termStore = (depth == 0 && termIdx < n && frames.get(termIdx).storeType >= 0)
                    ? frames.get(termIdx).storeType : -1;
            boolean termAscend = (depth > 0) && (
                    (termIdx < n && frames.get(termIdx).actionKind == ACT_ASCEND)
                    || (termIdx >= n && nextDepthAfter >= 0 && nextDepthAfter < depth));
            boolean termDescend = (termIdx < n && frames.get(termIdx).actionKind == ACT_DESCEND)
                    || (termIdx >= n && nextDepthAfter > depth);
            boolean termStageUp = depth > 0 && !termAscend && !termDescend && termStore < 0
                    && (frames.get(cEnd).standingOnUpStairs
                    || (termIdx < n && frames.get(termIdx).standingOnUpStairs
                        && frames.get(termIdx).actionKind != ACT_ASCEND));
            boolean termSearch = depth > 0 && termIdx < n && frames.get(termIdx).actionKind == ACT_SEARCH;

            int maxExplored = f.exploredTiles;
            boolean anyOpenDoor = false;
            Set<Integer> uniquePos = new HashSet<>();
            int moveSteps = 0;
            int checkEnd = Math.min(n - 1, termIdx);
            for (int j = cStart; j <= checkEnd; j++) {
                StepFrame fj = frames.get(j);
                if (fj.exploredTiles > maxExplored) maxExplored = fj.exploredTiles;
                if (j <= cEnd) {
                    if (fj.actionKind == ACT_OPEN_DOOR) anyOpenDoor = true;
                    if (fj.actionKind == ACT_MOVE) moveSteps++;
                    if (fj.playerX >= 0) uniquePos.add(FloorMemory.packPos(fj.playerX, fj.playerY));
                }
            }

            // Oscillation filter: drop pure back-and-forth loops that achieve nothing.
            boolean anyTerminalGoal = termStore >= 0 || termAscend || termDescend || termStageUp || termSearch;
            boolean anyProgress = (maxExplored > f.exploredTiles) || anyOpenDoor
                    || chainHasLootPickup(frames, cStart, cEnd, checkEnd);
            if (!anyTerminalGoal && !anyProgress && moveSteps >= 3) {
                StepFrame fEnd = frames.get(cEnd);
                int netDist = (f.playerX >= 0 && fEnd.playerX >= 0)
                        ? Math.max(Math.abs(fEnd.playerX - f.playerX), Math.abs(fEnd.playerY - f.playerY))
                        : 0;
                if (uniquePos.size() <= 2 || netDist <= 1) {
                    stats.oscillationChainsDropped++;
                    i = cEnd;
                    continue;
                }
            }

            // Assign causal hindsight labels along [cStart .. min(cEnd, emitLimit - 1)]
            int prevLabel = -1;
            int lastEmittedT = Integer.MIN_VALUE / 2;
            boolean emittedAnyInChain = false;
            int loopEnd = Math.min(cEnd, emitLimit - 1);

            for (int t = cStart; t <= loopEnd; t++) {
                StepFrame ft = frames.get(t);
                if (!ft.isCandidate || ft.actionKind == ACT_SKIP) continue;
                if (Integer.bitCount(ft.legalMaskBits) < 2) {
                    stats.singleChoiceSkipped++;
                    continue;
                }

                NavSkill label = resolveCausalLabel(frames, t, cEnd, termIdx, horizon,
                        termStore, termAscend, termDescend, termStageUp, termSearch);
                if (label == null || !isLegal(ft.legalMaskBits, label)) {
                    continue;
                }

                int ord = label.ordinal();
                boolean isBoundary = !emittedAnyInChain || ord != prevLabel;
                boolean isStride = (t - lastEmittedT) >= stride;
                if (isBoundary || isStride) {
                    emit(ft, label, out, stats);
                    emittedAnyInChain = true;
                    lastEmittedT = t;
                }
                prevLabel = ord;
            }

            i = cEnd;
        }
    }

    private static NavSkill resolveCausalLabel(List<StepFrame> frames, int t, int cEnd, int termIdx, int horizon,
            int termStore, boolean termAscend, boolean termDescend, boolean termStageUp, boolean termSearch) {
        StepFrame ft = frames.get(t);
        int n = frames.size();
        int winEnd = Math.min(Math.min(n - 1, termIdx), t + horizon);
        boolean reachesEnd = (termIdx <= t + horizon);

        // 1. Direct loot pickup of a coordinate that was ALREADY remembered at step t.
        if (ft.depth > 0 && isLegal(ft.legalMaskBits, NavSkill.FETCH_LOOT) && ft.rememberedLootPacked.length > 0) {
            int lootLimit = Math.min(winEnd, t + 25);
            int maxDirectSteps = Math.max(4, (int) Math.ceil((ft.distNearestLoot >= 0 ? ft.distNearestLoot : 10) * 1.5 + 6));
            for (int u = t + 1; u <= lootLimit; u++) {
                StepFrame fu = frames.get(u);
                if (fu.playerX < 0) continue;
                int posU = FloorMemory.packPos(fu.playerX, fu.playerY);
                if (!containsInt(ft.rememberedLootPacked, posU)) continue;
                boolean pickedUp = didPickupAt(frames, u);
                if (pickedUp && (u - t) <= maxDirectSteps) {
                    return NavSkill.FETCH_LOOT;
                }
            }
        }

        // 2. Town shop entry
        if (termStore >= 0 && reachesEnd) {
            NavSkill shopSkill = NavSkill.townShop(termStore);
            if (isLegal(ft.legalMaskBits, shopSkill)) {
                int dShop = (ft.distTownShops != null && termStore < ft.distTownShops.length)
                        ? ft.distTownShops[termStore] : -1;
                int rem = termIdx - t;
                if (dShop < 0 || rem <= dShop * 1.6 + 8) {
                    return shopSkill;
                }
            }
            if (isLegal(ft.legalMaskBits, NavSkill.EXPLORE)) {
                return NavSkill.EXPLORE;
            }
            return isLegal(ft.legalMaskBits, shopSkill) ? shopSkill : null;
        }

        // 3. Ascend '<'
        if (termAscend && reachesEnd) {
            if (isLegal(ft.legalMaskBits, NavSkill.GOTO_UP_STAIRS)) {
                int rem = termIdx - t;
                if (ft.distUpStairs >= 0 && rem <= ft.distUpStairs * 1.6 + 8) {
                    return NavSkill.GOTO_UP_STAIRS;
                }
            }
            if (isLegal(ft.legalMaskBits, NavSkill.EXPLORE) && hasExploreProgress(frames, t, winEnd, cEnd)) {
                return NavSkill.EXPLORE;
            }
            if (isLegal(ft.legalMaskBits, NavSkill.GOTO_UP_STAIRS)) {
                return NavSkill.GOTO_UP_STAIRS;
            }
            return isLegal(ft.legalMaskBits, NavSkill.EXPLORE) ? NavSkill.EXPLORE : null;
        }

        // 4. Descend '>'
        if (termDescend && reachesEnd) {
            if (isLegal(ft.legalMaskBits, NavSkill.GOTO_DOWN_STAIRS)) {
                int rem = termIdx - t;
                if (ft.distDownStairs >= 0 && rem <= ft.distDownStairs * 1.6 + 8) {
                    return NavSkill.GOTO_DOWN_STAIRS;
                }
            }
            if (isLegal(ft.legalMaskBits, NavSkill.EXPLORE) && hasExploreProgress(frames, t, winEnd, cEnd)) {
                return NavSkill.EXPLORE;
            }
            if (isLegal(ft.legalMaskBits, NavSkill.GOTO_DOWN_STAIRS)) {
                return NavSkill.GOTO_DOWN_STAIRS;
            }
            return isLegal(ft.legalMaskBits, NavSkill.EXPLORE) ? NavSkill.EXPLORE : null;
        }

        // 5. Stage at '<' (walked onto '<' and stopped/rested/fought without ascending)
        if (termStageUp && reachesEnd) {
            if (isLegal(ft.legalMaskBits, NavSkill.STAGE_AT_UP_STAIRS)) {
                int rem = cEnd - t;
                if (ft.distUpStairs >= 0 && rem <= ft.distUpStairs * 1.6 + 6) {
                    return NavSkill.STAGE_AT_UP_STAIRS;
                }
            }
            if (isLegal(ft.legalMaskBits, NavSkill.EXPLORE) && hasExploreProgress(frames, t, winEnd, cEnd)) {
                return NavSkill.EXPLORE;
            }
            return isLegal(ft.legalMaskBits, NavSkill.STAGE_AT_UP_STAIRS) ? NavSkill.STAGE_AT_UP_STAIRS : null;
        }

        // 6. Search dead end (ended in 's' with no frontiers left)
        if (termSearch && reachesEnd && ft.frontierTiles == 0 && isLegal(ft.legalMaskBits, NavSkill.SEARCH_DEAD_END)) {
            return NavSkill.SEARCH_DEAD_END;
        }

        // 7. Exploration (revealed new everSeen tiles or opened a closed door)
        if (isLegal(ft.legalMaskBits, NavSkill.EXPLORE) && hasExploreProgress(frames, t, winEnd, cEnd)) {
            return NavSkill.EXPLORE;
        }

        return null;
    }

    private static boolean hasExploreProgress(List<StepFrame> frames, int t, int winEnd, int cEnd) {
        int baseExplored = frames.get(t).exploredTiles;
        int doorEnd = Math.min(cEnd, winEnd);
        for (int u = t; u <= winEnd; u++) {
            StepFrame fu = frames.get(u);
            if (fu.exploredTiles > baseExplored) return true;
            if (u <= doorEnd && fu.actionKind == ACT_OPEN_DOOR) return true;
        }
        return false;
    }

    private static boolean chainHasLootPickup(List<StepFrame> frames, int cStart, int cEnd, int checkEnd) {
        for (int t = cStart; t <= cEnd; t++) {
            StepFrame ft = frames.get(t);
            if (ft.rememberedLootPacked.length == 0) continue;
            int lim = Math.min(checkEnd, t + 25);
            for (int u = t + 1; u <= lim; u++) {
                StepFrame fu = frames.get(u);
                if (fu.playerX >= 0 && containsInt(ft.rememberedLootPacked, FloorMemory.packPos(fu.playerX, fu.playerY))
                        && didPickupAt(frames, u)) {
                    return true;
                }
            }
        }
        return false;
    }

    private static boolean didPickupAt(List<StepFrame> frames, int u) {
        StepFrame fu = frames.get(u);
        if (fu.actionKind == ACT_PICKUP) return true;
        if (u > 0) {
            StepFrame prev = frames.get(u - 1);
            if (fu.invSignature != prev.invSignature || fu.au > prev.au) return true;
        }
        if (u + 1 < frames.size()) {
            StepFrame next = frames.get(u + 1);
            if (next.invSignature != fu.invSignature || next.au > fu.au) return true;
        }
        return false;
    }

    private static void emit(StepFrame f, NavSkill skill, List<SkillExample> out, ExtractionStats stats) {
        int ord = skill.ordinal();
        if (((f.legalMaskBits >>> ord) & 1) == 0) {
            throw new IllegalStateException("Causal legality violation: " + skill + " not in legalMask " + f.legalMaskBits);
        }
        out.add(new SkillExample(f.feats, f.raceId, f.classId, f.legalMaskBits, ord));
        stats.skillCounts[ord]++;
    }

    private static boolean isLegal(int legalMaskBits, NavSkill sk) {
        return sk != null && ((legalMaskBits >>> sk.ordinal()) & 1) != 0;
    }

    private static boolean containsInt(int[] arr, int val) {
        for (int v : arr) {
            if (v == val) return true;
        }
        return false;
    }

    static int classifyKeys(int[] keys) {
        if (keys == null || keys.length == 0) return ACT_SKIP;
        if (BcPlay.isBorgHousekeeping(keys) || BcPlay.isGearMgmtCommand(keys)) return ACT_SKIP;
        int i = 0;
        while (i < keys.length && (keys[i] == Keys.ESCAPE || keys[i] == Keys.ENTER)) i++;
        if (i >= keys.length) return ACT_SKIP;
        int k0 = keys[i];
        if (k0 == '>') return ACT_DESCEND;
        if (k0 == '<') return ACT_ASCEND;
        if (k0 == 'R') return ACT_REST;
        if (k0 == 's') return ACT_SEARCH;
        if (k0 == 'g') return ACT_PICKUP;
        if (k0 == 'o' || k0 == '+') return ACT_OPEN_DOOR;
        if ((k0 >= '1' && k0 <= '4') || (k0 >= '6' && k0 <= '9')) return ACT_MOVE;
        if (k0 == '.' && i + 1 < keys.length) {
            int k1 = keys[i + 1];
            if ((k1 >= '1' && k1 <= '4') || (k1 >= '6' && k1 <= '9')) return ACT_MOVE;
        }
        return ACT_OTHER;
    }

    private static int invenSignature(Snapshot s) {
        return panelSignature(s, Snapshot.INVEN, 1, Snapshot.ROWS);
    }

    private static int panelSignature(Snapshot s, int panel, int rowStart, int rowEnd) {
        int h = 1;
        for (int y = rowStart; y < rowEnd; y++) {
            String r = s.panelRow(panel, y);
            if (!r.isBlank()) {
                h = 31 * h + y;
                h = 31 * h + r.hashCode();
            }
        }
        return h;
    }

    // =========================================================================
    // Compact Binary .skil.gz Serialization
    // =========================================================================

    public static void writeHeader(DataOutputStream out) throws IOException {
        out.writeInt(MAGIC);
        out.writeInt(VERSION);
        out.writeInt(SkillFeatureEncoder.FEAT_DIM);
        out.writeInt(NavSkill.NUM_SKILLS);
    }

    public static void writeExample(DataOutputStream out, SkillExample ex) throws IOException {
        out.writeByte(ex.raceId);
        out.writeByte(ex.classId);
        out.writeShort(ex.legalMaskBits);
        out.writeByte(ex.label);
        for (int i = 0; i < ex.feats.length; i++) {
            out.writeFloat(ex.feats[i]);
        }
    }

    public static ExampleReader openReader(Path file) throws IOException {
        return new ExampleReader(file);
    }

    public static final class ExampleReader implements AutoCloseable {
        private final DataInputStream in;
        private final int featDim;
        private final int numSkills;

        ExampleReader(Path file) throws IOException {
            this.in = new DataInputStream(new BufferedInputStream(
                    new GZIPInputStream(Files.newInputStream(file), 65536), 65536));
            int magic = in.readInt();
            if (magic != MAGIC) {
                in.close();
                throw new IOException(file + ": bad magic " + Integer.toHexString(magic));
            }
            int version = in.readInt();
            if (version != VERSION) {
                in.close();
                throw new IOException(file + ": unsupported version " + version);
            }
            this.featDim = in.readInt();
            this.numSkills = in.readInt();
            if (this.featDim != SkillFeatureEncoder.FEAT_DIM || this.numSkills != NavSkill.NUM_SKILLS) {
                in.close();
                throw new IOException(file + ": schema mismatch featDim=" + featDim
                        + " (expected " + SkillFeatureEncoder.FEAT_DIM + "), numSkills=" + numSkills);
            }
        }

        public int featDim() { return featDim; }
        public int numSkills() { return numSkills; }

        /** Reads the next {@link SkillExample}, or {@code null} at EOF. */
        public SkillExample next() throws IOException {
            int race;
            try {
                race = in.readUnsignedByte();
            } catch (EOFException e) {
                return null;
            }
            int cls = in.readUnsignedByte();
            int legalBits = in.readUnsignedShort();
            int label = in.readUnsignedByte();
            float[] feats = new float[featDim];
            for (int i = 0; i < featDim; i++) {
                feats[i] = in.readFloat();
            }
            return new SkillExample(feats, race, cls, legalBits, label);
        }

        /** Fast-skips one record without allocating arrays; returns false at EOF. */
        public boolean skipNext() throws IOException {
            int b = in.read();
            if (b < 0) return false;
            in.skipNBytes(4L + featDim * 4L);
            return true;
        }

        @Override
        public void close() throws IOException {
            in.close();
        }
    }
}
