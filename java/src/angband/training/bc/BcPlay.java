package angband.training.bc;

import angband.training.AngbandEnv;
import angband.training.Keys;
import angband.training.MpsAutoreleasePool;
import angband.training.Snapshot;
import angband.training.TraceWriter;
import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearEvaluator;
import angband.training.gear.GearFeatureEncoder;
import angband.training.gear.GearProps;
import angband.training.inven.InvenCatalog;
import angband.training.inven.InvenCatalog.InvenItem;
import angband.training.inven.InvenCatalog.PackSlot;
import angband.training.inven.InvenEvaluator;
import angband.training.inven.InvenFeatureEncoder.PackState;
import angband.training.inven.InvenProps;
import angband.training.items.ItemActions;
import angband.training.items.ItemCatalog;
import angband.training.nav.FloorMemory;
import angband.training.nav.GridPos;
import angband.training.nav.NavExecutor;
import angband.training.nav.NavMode;
import angband.training.nav.NavSkill;
import angband.training.skill.DiveReadiness;
import angband.training.skill.LearnedNavPlanner;
import angband.training.skill.SkillEvaluator;
import angband.training.spells.SpellPanel;
import angband.training.store.StoreController;
import angband.training.store.StoreScreen;
import angband.training.store.TownMemory;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.ParameterStore;

import java.io.IOException;
import java.io.PrintWriter;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicLong;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Plays Angband with a trained {@link BcPolicy} through {@link AngbandEnv} and reports how far
 * each character got (depth, level, cause of death), for comparison with the Borg.
 *
 * <p>Games run in parallel; every step the current screens of all games go through the model as
 * one batch, the LSTM state is carried per game, and each game's action is decoded key by key
 * (sampled, or greedy with {@code --temperature 0}).
 *
 * <p>The Borg queues the direction of some commands (open, close, disarm, aim) and sends it
 * only if the game asks; the trace appends it to the keys. So when an action ends in a
 * direction digit, the keys before it are sent first and the digit only if the game then asks
 * for a direction.
 *
 * <p>A wrong item letter leaves the game at its prompt, where move keys do nothing, and the
 * traces hardly ever show the Borg in that state. With {@code --escape-after N} the player
 * presses Esc after N actions that changed neither the screen nor the game time; these presses
 * are counted per game.
 *
 * <p>Spells are learned automatically: when the status bar shows a white "Study" (a carried book
 * has a spell the character can learn) and the game waits for a command, the player sends 'G',
 * the first book the game offers and, for classes that choose, the first learnable spell. The
 * Borg does this within a few decisions of it becoming possible, but it is far too rare in the
 * traces (a few times per character) for the model to copy. Turn it off with
 * {@code --no-auto-study}.
 *
 * <p>The model names items by kind (item tokens), not by letter. Before an action is sent its
 * items are looked up in the current pack ({@link ItemActions#resolve}); a missing item is
 * replaced by a substitute from the same group if there is one (e.g. a Staff of Teleportation
 * for a Scroll of Teleportation, any arrow for another arrow, the Phase Door spell for the
 * scroll), and a spell that can't be cast now by an item or spell of its group. Item tokens the
 * pack can't satisfy, and spell letters that can neither be cast nor substituted, are never
 * sampled.
 *
 * <p>Usage: BcPlay --model DIR|FILE [options] (see {@link #usage()}). Writes games.csv,
 * summary.txt, level-transitions.txt and, for the first --record games, a key log and the last
 * screens of the game.
 */
public final class BcPlay {

    private static void usage() {
        System.err.println("""
                usage: BcPlay --model <run dir | bc-NNNN.params> [options]
                  --games N          games to play in total (default 24)
                  --parallel P       games running at once (default 12)
                  --max-actions N    end a game after N actions (default 50000)
                  --stuck N          end a game after N actions without game time passing (default 300)
                  --escape-after N   press Esc after N actions that changed neither the screen nor the
                                     game time, e.g. at a prompt the model can't answer; 0 = never (default 20)
                  --temperature T    sampling temperature; 0 = always the most likely key (default 1.0)
                  --device mps|cpu   (default mps)
                  --angband DIR      Angband checkout with the built binary (default ../angband)
                  --out DIR          output directory (default runs/play-<timestamp>)
                  --record N         write logs for the first N games (default 4)
                  --record-screens N screens kept before the end of a recorded game (default 300)
                  --fixed            play Human Warriors instead of random characters
                  --no-auto-study    let the model learn spells itself instead of studying automatically
                  --raw              when --model is a directory, load bc-*.params instead of bc-ema-*.params
                  --gear-model PATH  optional GearScorer run dir or gear-NNNN.params to pick best/worst
                                     copy on w/d/s and block downgrades
                  --auto-wield       with --gear-model, automatically wield clear upgrades in pack
                  --wield-margin X   minimum score gain for --auto-wield (default 0.75)
                  --store-model PATH optional StoreController run dir or store-NNNN.params to handle
                                     buying, selling and exiting inside stores
                  --leave-bias X     logit bias added to LEAVE in --store-model (default 0.0)
                  --inven-model PATH optional InvenScorer run dir or inven-NNNN.params for pack
                                     equilibrium (StoreController + drop guard + --auto-inven)
                  --auto-inven       with --inven-model, enable active dungeon pack pruning and floor pickup
                  --pickup-margin X  minimum InvenScorer marginal score for --auto-inven pickup (default 0.75)
                  --nav-mode MODE    hybrid navigation mode: off, unstick, rule-hybrid, learned (default off)
                  --skill-model PATH optional SkillPolicy run dir or skill-NNNN.params (implies --nav-mode learned)
                  --skill-temp T     sampling temperature for --skill-model (default 0.0 = argmax)
                  --skill-down-bias X optional dungeon logit bias for GOTO_DOWN_STAIRS (default 0.0)
                  --skill-up-bias X  optional dungeon logit bias for GOTO_UP_STAIRS (default 0.0)
                  --skill-readiness-scale S DiveReadiness stair-modulation scale (default 1.0, 0.0 = off)
                  --seed S           (default 1)
                """);
        System.exit(2);
    }

    public static void main(String[] args) throws Exception {
        Path modelPath = null, gearModelPath = null, storeModelPath = null, invenModelPath = null,
                skillModelPath = null, out = null, angband = Path.of("../angband");
        int games = 24, parallel = 12, maxActions = 50_000, stuck = 300, escapeAfter = 20, record = 4, recordScreens = 300;
        double temperature = 1.0, skillTemp = 0.0;
        float wieldMargin = 0.75f, leaveBias = 0.0f, pickupMargin = 0.75f,
                skillDownBias = 0.0f, skillUpBias = 0.0f, skillReadinessScale = 1.0f;
        String device = "mps";
        boolean fixed = false, autoStudy = true, autoWield = false, autoInven = false, rawWeights = false;
        boolean navModeExplicit = false;
        NavMode navMode = NavMode.OFF;
        long seed = 1;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--model" -> modelPath = Path.of(args[++i]);
                case "--gear-model" -> gearModelPath = Path.of(args[++i]);
                case "--auto-wield" -> autoWield = true;
                case "--wield-margin" -> wieldMargin = Float.parseFloat(args[++i]);
                case "--store-model" -> storeModelPath = Path.of(args[++i]);
                case "--leave-bias" -> leaveBias = Float.parseFloat(args[++i]);
                case "--inven-model" -> invenModelPath = Path.of(args[++i]);
                case "--auto-inven" -> autoInven = true;
                case "--no-auto-inven" -> autoInven = false;
                case "--pickup-margin" -> pickupMargin = Float.parseFloat(args[++i]);
                case "--nav-mode" -> { navMode = NavMode.parse(args[++i]); navModeExplicit = true; }
                case "--skill-model" -> skillModelPath = Path.of(args[++i]);
                case "--skill-temp" -> skillTemp = Double.parseDouble(args[++i]);
                case "--skill-down-bias" -> skillDownBias = Float.parseFloat(args[++i]);
                case "--skill-up-bias" -> skillUpBias = Float.parseFloat(args[++i]);
                case "--skill-readiness-scale" -> skillReadinessScale = Float.parseFloat(args[++i]);
                case "--games" -> games = Integer.parseInt(args[++i]);
                case "--parallel" -> parallel = Integer.parseInt(args[++i]);
                case "--max-actions" -> maxActions = Integer.parseInt(args[++i].replace("_", ""));
                case "--stuck" -> stuck = Integer.parseInt(args[++i]);
                case "--escape-after" -> escapeAfter = Integer.parseInt(args[++i]);
                case "--temperature" -> temperature = Double.parseDouble(args[++i]);
                case "--device" -> device = args[++i];
                case "--angband" -> angband = Path.of(args[++i]);
                case "--out" -> out = Path.of(args[++i]);
                case "--record" -> record = Integer.parseInt(args[++i]);
                case "--record-screens" -> recordScreens = Integer.parseInt(args[++i]);
                case "--fixed" -> fixed = true;
                case "--no-auto-study" -> autoStudy = false;
                case "--raw" -> rawWeights = true;
                case "--seed" -> seed = Long.parseLong(args[++i]);
                default -> usage();
            }
        }
        if (modelPath == null) usage();
        if (skillModelPath != null && !navModeExplicit) {
            navMode = NavMode.LEARNED;
        }
        if (navMode == NavMode.LEARNED && skillModelPath == null) {
            System.err.println("--nav-mode learned requires --skill-model PATH");
            usage();
        }
        parallel = Math.max(1, Math.min(parallel, games));
        if (out == null) {
            out = Path.of("runs", "play-" + LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss")));
        }
        Files.createDirectories(out);
        Files.writeString(out.resolve("run.txt"), "args: " + String.join(" ", args) + "\n");

        Device dev = "mps".equals(device) ? Device.of("mps", 0) : Device.fromName(device);
        try (Model model = loadModel(modelPath, dev, rawWeights);
             GearEvaluator gear = gearModelPath != null ? GearEvaluator.load(gearModelPath, Device.cpu()) : null;
             InvenEvaluator inven = invenModelPath != null ? InvenEvaluator.load(invenModelPath, Device.cpu()) : null;
             StoreController storeCtrl = storeModelPath != null ? StoreController.load(storeModelPath, Device.cpu()) : null;
             SkillEvaluator skill = (navMode == NavMode.LEARNED && skillModelPath != null)
                     ? SkillEvaluator.load(skillModelPath, Device.cpu()) : null) {
            if (gear != null) System.out.printf("gear model %s on %s (auto-wield=%s, margin=%.2f)%n", gearModelPath, gear.device(), autoWield, wieldMargin);
            if (inven != null) System.out.printf("inven model %s on %s (auto-inven=%s, pickup-margin=%.2f)%n", invenModelPath, inven.device(), autoInven, pickupMargin);
            if (storeCtrl != null) System.out.printf("store model %s on %s (leave-bias=%.2f%s)%n",
                    storeModelPath, storeCtrl.device(), leaveBias,
                    storeCtrl.policy().wasWidenedFromLegacyV1() ? ", widened legacy v1" : "");
            if (skill != null) {
                System.out.printf("skill model %s on %s (featDim=%d, nav-mode=%s, skill-temp=%.2f, down-bias=%.2f, up-bias=%.2f, readiness-scale=%.2f)%n",
                        skillModelPath, skill.device(), skill.policy().featDim(), navMode.cliName(),
                        skillTemp, skillDownBias, skillUpBias, skillReadinessScale);
            } else if (navMode != NavMode.OFF) {
                System.out.printf("nav mode %s%n", navMode.cliName());
            }
            new BcPlay(model, gear, autoWield, wieldMargin, inven, autoInven, pickupMargin, storeCtrl, leaveBias,
                    angband, out, games, parallel, maxActions, stuck, escapeAfter, temperature, record,
                    recordScreens, fixed, autoStudy, seed, null, navMode, skill, skillTemp,
                    skillDownBias, skillUpBias, skillReadinessScale).run();
        }
    }

    /** Configuration for On-Policy Expert-Recovery Burst DAgger rollout collection. */
    record DaggerConfig(
            Path traceDir,
            long targetDecisions,
            int burstLen,
            int burstMax,
            double probeProb,
            int burstCooldown,
            int unstickAfter,
            int maxRecordsPerGame,
            double[] temperatures,
            boolean recordPrompts,
            int contextSteps) {}

    static void runDagger(Model model, GearEvaluator gear, boolean autoWield, float wieldMargin,
            StoreController storeCtrl, float leaveBias, Path angband, Path out,
            int maxGames, int parallel, int maxActions, int stuck, int escapeAfter,
            int record, int recordScreens, boolean fixed, boolean autoStudy, long seed,
            DaggerConfig dagger) throws Exception {
        runDagger(model, gear, autoWield, wieldMargin, null, false, 0.75f, storeCtrl, leaveBias,
                angband, out, maxGames, parallel, maxActions, stuck, escapeAfter,
                record, recordScreens, fixed, autoStudy, seed, dagger);
    }

    static void runDagger(Model model, GearEvaluator gear, boolean autoWield, float wieldMargin,
            InvenEvaluator inven, boolean autoInven, float pickupMargin,
            StoreController storeCtrl, float leaveBias, Path angband, Path out,
            int maxGames, int parallel, int maxActions, int stuck, int escapeAfter,
            int record, int recordScreens, boolean fixed, boolean autoStudy, long seed,
            DaggerConfig dagger) throws Exception {
        new BcPlay(model, gear, autoWield, wieldMargin, inven, autoInven, pickupMargin, storeCtrl, leaveBias,
                angband, out, maxGames, parallel, maxActions, stuck, escapeAfter, dagger.temperatures()[0],
                record, recordScreens, fixed, autoStudy, seed, dagger).run();
    }

    /** Loads a run directory's latest checkpoint (preferring bc-ema-*.params), or a given .params file. */
    static Model loadModel(Path path, Device dev) throws Exception {
        return loadModel(path, dev, false);
    }

    static Model loadModel(Path path, Device dev, boolean rawWeights) throws Exception {
        Model model = Model.newInstance("bc", dev);
        model.setBlock(new BcPolicyV2());
        String prefix;
        if (Files.isDirectory(path)) {
            // Pass the epoch explicitly: DJL's default lookup matches only 4-digit epochs (\d{4}).
            long emaBatch = rawWeights ? -1L : BcTrain.latestBatchOrNone(path, "bc-ema");
            if (emaBatch >= 0) {
                prefix = "bc-ema";
                model.load(path, prefix, Map.of("epoch", String.valueOf(emaBatch)));
            } else {
                prefix = "bc";
                long batch = BcTrain.latestBatch(path);
                model.load(path, prefix, Map.of("epoch", String.valueOf(batch)));
            }
        } else {
            Matcher m = Pattern.compile("(.+)-(\\d+)\\.params").matcher(path.getFileName().toString());
            if (!m.matches()) throw new IllegalArgumentException("expected a run directory or <prefix>-NNNN.params: " + path);
            prefix = m.group(1);
            model.load(path.toAbsolutePath().getParent(), prefix, Map.of("epoch", m.group(2)));
        }
        int widenedFrom = ((BcPolicyV2) model.getBlock()).widenedFromStats();
        String widened = widenedFrom == 0 ? "" : ", widened stats " + widenedFrom + "->" + ObservationEncoder.STATS;
        System.out.printf("model %s (BcPolicyV2, %s batch %s%s) on %s%n", path, prefix, model.getProperty("Epoch"), widened, dev);
        return model;
    }

    private final Model model;
    private final BcPolicyV2 policy;
    private final GearEvaluator gear;
    private final boolean autoWield;
    private final float wieldMargin;
    private final InvenEvaluator inven;
    private final boolean autoInven;
    private final float pickupMargin;
    private final StoreController storeCtrl;
    private final float leaveBias;
    private final Path angband, out;
    private final int games, parallel, maxActions, stuck, escapeAfter, record, recordScreens;
    private final double temperature;
    private final boolean fixed, autoStudy;
    private final long seed;
    private final DaggerConfig dagger;
    private final DaggerStats daggerStats;
    private final NavMode navMode;
    private final SkillEvaluator skillEvaluator;
    private final double skillTemp;
    private final float skillDownBias;
    private final float skillUpBias;
    private final float skillReadinessScale;
    private final Map<String, Integer> actionCounts = new HashMap<>();
    private final List<Game> finished = new ArrayList<>();
    private PrintWriter levelLog;
    private int started;

    private BcPlay(Model model, GearEvaluator gear, boolean autoWield, float wieldMargin,
            InvenEvaluator inven, boolean autoInven, float pickupMargin,
            StoreController storeCtrl, float leaveBias, Path angband, Path out,
            int games, int parallel, int maxActions, int stuck, int escapeAfter, double temperature, int record,
            int recordScreens, boolean fixed, boolean autoStudy, long seed, DaggerConfig dagger) {
        this(model, gear, autoWield, wieldMargin, inven, autoInven, pickupMargin, storeCtrl, leaveBias,
                angband, out, games, parallel, maxActions, stuck, escapeAfter, temperature, record,
                recordScreens, fixed, autoStudy, seed, dagger, NavMode.OFF, null, 0.0, 0.0f, 0.0f, 1.0f);
    }

    private BcPlay(Model model, GearEvaluator gear, boolean autoWield, float wieldMargin,
            InvenEvaluator inven, boolean autoInven, float pickupMargin,
            StoreController storeCtrl, float leaveBias, Path angband, Path out,
            int games, int parallel, int maxActions, int stuck, int escapeAfter, double temperature, int record,
            int recordScreens, boolean fixed, boolean autoStudy, long seed, DaggerConfig dagger, NavMode navMode,
            SkillEvaluator skillEvaluator, double skillTemp, float skillDownBias, float skillUpBias,
            float skillReadinessScale) {
        this.model = model;
        this.policy = (BcPolicyV2) model.getBlock();
        this.gear = gear;
        this.autoWield = autoWield && gear != null;
        this.wieldMargin = wieldMargin;
        this.inven = inven;
        this.autoInven = autoInven && inven != null;
        this.pickupMargin = pickupMargin;
        this.storeCtrl = storeCtrl;
        this.leaveBias = leaveBias;
        this.angband = angband;
        this.out = out;
        this.games = games;
        this.parallel = parallel;
        this.maxActions = maxActions;
        this.stuck = stuck;
        this.escapeAfter = escapeAfter;
        this.temperature = temperature;
        this.record = record;
        this.recordScreens = recordScreens;
        this.fixed = fixed;
        this.autoStudy = autoStudy;
        this.seed = seed;
        this.dagger = dagger;
        this.daggerStats = dagger != null ? new DaggerStats() : null;
        this.navMode = navMode != null ? navMode : NavMode.OFF;
        this.skillEvaluator = skillEvaluator;
        this.skillTemp = Math.max(0.0, skillTemp);
        this.skillDownBias = skillDownBias;
        this.skillUpBias = skillUpBias;
        this.skillReadinessScale = Math.max(0.0f, skillReadinessScale);
    }

    /** Deterministic per-game 64-bit seed (SplitMix64) so game N is paired across configs regardless of slot scheduling. */
    static long gameSeed(long baseSeed, int gameId) {
        long x = baseSeed * 0x9E3779B97F4A7C15L + gameId * 0xBF58476D1CE4E5B9L;
        x = (x ^ (x >>> 30)) * 0xBF58476D1CE4E5B9L;
        x = (x ^ (x >>> 27)) * 0x94D049BB133111EBL;
        return x ^ (x >>> 31);
    }

    record BurstRec(long life, Snapshot snap, int[] keys, int qdir) {}

    private enum BurstTrigger { DANGER, STUCK, OSCILLATE, PROBE }

    /** One game slot: an Angband process and the game currently played in it. */
    private final class Slot {
        final AngbandEnv env;
        final ObservationEncoder.StepState stepState = new ObservationEncoder.StepState();
        final TraceWriter writer;
        final FloorMemory floorMemory;
        final NavExecutor navExecutor;
        final Random skillRng = new Random();
        NavExecutor.Decision pendingNav;
        long life = -1;
        boolean inDanger;
        Game game;
        Snapshot screen;
        boolean reset = true;
        int burstRemaining;
        int burstMaxRemaining;
        boolean burstIsStart;
        boolean burstWasDanger;
        BurstTrigger burstTrigger;
        int burstCooldown;
        int dangerCooldown;
        int oscCooldown;
        int gameDaggerRecords;
        final int[] recentMoveDirs = new int[6];
        int recentMovePos;
        int recentMoveCount;
        final ArrayDeque<Snapshot> contextRing = new ArrayDeque<>();
        final List<Snapshot> burstContext = new ArrayList<>();
        final List<BurstRec> burstBuf = new ArrayList<>();

        Slot(int i) throws IOException {
            env = new AngbandEnv(angband, (dagger != null ? "dg" : "bc") + i, fixed, true, true);
            writer = dagger != null
                    ? new TraceWriter(dagger.traceDir().resolve(String.format("worker-%02d.btr.zst", i)))
                    : null;
            floorMemory = navMode != NavMode.OFF ? new FloorMemory() : null;
            navExecutor = navMode == NavMode.OFF ? null
                    : (navMode == NavMode.LEARNED
                            ? new NavExecutor(navMode, new LearnedNavPlanner(skillEvaluator, skillTemp,
                                    skillDownBias, skillUpBias, skillReadinessScale, skillRng))
                            : new NavExecutor(navMode));
        }

        void resetBurstState() {
            burstRemaining = 0;
            burstMaxRemaining = 0;
            burstIsStart = false;
            burstWasDanger = false;
            burstTrigger = null;
            burstCooldown = 0;
            dangerCooldown = 0;
            oscCooldown = 0;
            gameDaggerRecords = 0;
            clearRecentMoves();
            contextRing.clear();
            burstContext.clear();
            burstBuf.clear();
        }

        void recordContext(Snapshot snap, int maxSteps) {
            if (maxSteps <= 0 || snap == null) return;
            contextRing.addLast(snap);
            while (contextRing.size() > maxSteps) contextRing.removeFirst();
        }

        void clearRecentMoves() {
            Arrays.fill(recentMoveDirs, 0);
            recentMovePos = 0;
            recentMoveCount = 0;
        }

        void recordStudentMove(int[] action) {
            int dir = (action != null && action.length == 1 && action[0] >= '1' && action[0] <= '9' && action[0] != '5')
                    ? (action[0] - '0') : 0;
            recentMoveDirs[recentMovePos] = dir;
            recentMovePos = (recentMovePos + 1) % recentMoveDirs.length;
            if (recentMoveCount < recentMoveDirs.length) recentMoveCount++;
        }

        /** True if the student's recent moves contain >= 3 immediate opposite-direction reversals (e.g. 4<->6, 1<->9). */
        boolean isOscillating() {
            if (recentMoveCount < 4) return false;
            int n = recentMoveCount;
            int start = (recentMovePos - n + recentMoveDirs.length) % recentMoveDirs.length;
            int reversals = 0;
            int prev = recentMoveDirs[start];
            for (int k = 1; k < n; k++) {
                int cur = recentMoveDirs[(start + k) % recentMoveDirs.length];
                if (prev != 0 && cur != 0 && prev + cur == 10) reversals++;
                prev = cur;
            }
            return reversals >= 3;
        }
    }

    private void run() throws Exception {
        Files.deleteIfExists(out.resolve("starvation-poison-deaths.txt"));
        ExecutorService pool = Executors.newFixedThreadPool(parallel);
        Slot[] slots = new Slot[parallel];
        long start = System.nanoTime(), lastReport = start;
        try (PrintWriter csv = new PrintWriter(Files.newBufferedWriter(out.resolve("games.csv")));
             PrintWriter lvlLog = new PrintWriter(Files.newBufferedWriter(out.resolve("level-transitions.txt")));
             NDManager stateManager = model.getNDManager().newSubManager()) {
            this.levelLog = lvlLog;
            csv.println(Game.CSV_HEADER);
            lvlLog.println(LEVEL_LOG_HEADER);
            for (int i = 0; i < parallel; i++) slots[i] = new Slot(i);
            parallelFor(pool, slots, s -> startGame(s));

            NDManager root = model.getNDManager();
            ParameterStore ps = new ParameterStore(root, false);
            NDArray h = stateManager.zeros(new Shape(parallel, BcPolicyV2.HIDDEN));
            NDArray c = stateManager.zeros(new Shape(parallel, BcPolicyV2.HIDDEN));
            while (Arrays.stream(slots).anyMatch(s -> s.game != null)) {
                if (dagger != null && daggerStats.recordsWritten.get() >= dagger.targetDecisions()) {
                    for (Slot s : slots) {
                        flushBurst(s);
                        if (s.game != null && s.game.outcome == null) {
                            s.game.outcome = "target";
                            s.game.finish();
                            synchronized (finished) {
                                finished.add(s.game);
                            }
                            csv.println(s.game.csv());
                            csv.flush();
                            s.game = null;
                        }
                    }
                    break;
                }
                int[][] actions;
                try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(root);
                     NDManager sub = root.newSubManager()) {
                    Batch b = new Batch(parallel, 1);
                    for (int i = 0; i < parallel; i++) {
                        boolean reset = slots[i].reset || slots[i].game == null;
                        if (reset) slots[i].stepState.reset();
                        slots[i].inDanger = ObservationEncoder.encode(slots[i].screen, slots[i].stepState, reset, b, i);
                        b.reset[i] = reset ? 1 : 0;
                        slots[i].reset = false;
                    }
                    NDList nd = BatchTensors.toNDList(sub, b);
                    // Move previous h/c into sub so LSTM intermediates land on sub and old h/c are freed on sub.close().
                    h.attach(sub);
                    c.attach(sub);
                    NDList core = policy.core(ps, BcPolicyV2.inputs(nd, nd.get(BatchTensors.ACTION_IN), h, c), false);
                    actions = decode(sub, ps, core.get(0), core.get(3), core.get(4), slots);
                    NDArray nh = core.get(1), nc = core.get(2);
                    nh.attach(stateManager);
                    nc.attach(stateManager);
                    h = nh;
                    c = nc;
                }
                final int[][] acts = actions;
                parallelFor(pool, slots, s -> act(s, acts[indexOf(slots, s)]));

                for (Slot s : slots) {
                    if (s.game != null && s.game.outcome != null) {
                        if (dagger != null) flushBurst(s);
                        if (s.navExecutor != null) {
                            s.game.navInterrupts = s.navExecutor.interruptCount();
                            s.game.navBlocked = s.navExecutor.blockedCount();
                        }
                        s.game.finish();
                        synchronized (finished) {
                            finished.add(s.game);
                        }
                        csv.println(s.game.csv());
                        csv.flush();
                        System.out.println(s.game.summaryLine());
                        s.game = null;
                        s.pendingNav = null;
                    }
                }
                List<Slot> idle = new ArrayList<>();
                boolean moreNeeded = dagger == null || daggerStats.recordsWritten.get() < dagger.targetDecisions();
                for (Slot s : slots) if (s.game == null && started < games && moreNeeded) idle.add(s);
                if (!idle.isEmpty()) parallelFor(pool, idle.toArray(new Slot[0]), s -> startGame(s));

                long now = System.nanoTime();
                if (now - lastReport > 30_000_000_000L) {
                    long total = Arrays.stream(slots).filter(s -> s.game != null).mapToLong(s -> s.game.actions).sum()
                            + finished.stream().mapToLong(g -> g.actions).sum();
                    if (dagger != null) {
                        long rec = daggerStats.recordsWritten.get();
                        System.out.printf("  %s  %,d / %,d DAgger records (%.1f%%), %d games done, %,.0f rec/s, bursts %,d (D:%d S:%d O:%d P:%d), entry-agree %.1f%% (danger %.1f%%)%n",
                                elapsed(now - start), rec, dagger.targetDecisions(),
                                100.0 * rec / Math.max(1, dagger.targetDecisions()),
                                finished.size(), rec * 1e9 / (now - start),
                                daggerStats.burstsFlushed.get(),
                                daggerStats.burstsDanger.get(), daggerStats.burstsStuck.get(),
                                daggerStats.burstsOscillate.get(), daggerStats.burstsProbe.get(),
                                daggerStats.agreePct(), daggerStats.dangerAgreePct());
                    } else {
                        System.out.printf("  %s  %d/%d games done, %,d actions, %,.0f actions/s%n", elapsed(now - start),
                                finished.size(), games, total, total * 1e9 / (now - start));
                    }
                    lastReport = now;
                }
            }
        } finally {
            this.levelLog = null;
            pool.shutdownNow();
            for (Slot s : slots) {
                if (s != null) {
                    if (s.writer != null) {
                        try {
                            s.writer.close();
                        } catch (IOException e) {
                            System.err.println("error closing " + s.writer.path() + ": " + e.getMessage());
                        }
                    }
                    s.env.close();
                }
            }
        }
        long dur = System.nanoTime() - start;
        String summary = summary(dur);
        System.out.print(summary);
        Files.writeString(out.resolve("summary.txt"), summary);
        if (dagger != null) {
            String dReport = daggerStats.report(dur);
            System.out.print(dReport);
            Files.writeString(out.resolve("dagger-stats.txt"), dReport);
            if (!out.toAbsolutePath().equals(dagger.traceDir().toAbsolutePath())) {
                Files.writeString(dagger.traceDir().resolve("dagger-stats.txt"), dReport);
            }
        }
    }

    private static int indexOf(Slot[] slots, Slot s) {
        for (int i = 0; i < slots.length; i++) if (slots[i] == s) return i;
        throw new IllegalStateException();
    }

    private void startGame(Slot s) {
        int id;
        synchronized (this) {
            if (started >= games) return;
            id = ++started;
        }
        try {
            long gSeed = gameSeed(seed, id);
            double gameTemp = dagger != null
                    ? dagger.temperatures()[(id - 1) % dagger.temperatures().length]
                    : temperature;
            s.screen = s.env.reset(gSeed);
            if (dagger != null) s.life++;
            s.game = new Game(id, gSeed, gameTemp, s.screen, id <= record);
            s.reset = true;
            s.stepState.reset();
            s.resetBurstState();
            s.pendingNav = null;
            if (navMode != NavMode.OFF) {
                s.skillRng.setSeed(gSeed ^ 0x517CC1B727220A95L);
                s.floorMemory.reset();
                s.navExecutor.reset();
                updateNavState(s);
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /**
     * Queries the exact C panel offset, updates {@link FloorMemory}, and evaluates {@link NavExecutor}
     * on the worker thread so the GPU batch loop never blocks on panel queries or BFS.
     */
    private void updateNavState(Slot s) {
        Game g = s.game;
        if (navMode == NavMode.OFF || g == null || g.outcome != null || s.screen == null || s.screen.isDead()) {
            s.pendingNav = null;
            return;
        }
        try {
            AngbandEnv.PanelOffset panel = s.env.queryPanel();
            s.floorMemory.update(s.screen, panel);
            if (g.droppedOnCurrentTile && s.floorMemory.hasPlayerPos()) {
                s.floorMemory.ignoreLoot(s.floorMemory.playerPos());
                g.droppedOnCurrentTile = false;
            }
            int depth = s.screen.stat(Snapshot.DEPTH);
            boolean blockDive = (storeCtrl != null || inven != null)
                    && depth == 0 && g.townActions < 80 && s.screen.stat(Snapshot.AU) >= 6
                    && needsTownSuppliesBeforeDive(s.screen);
            int blockedStoresMask = g.blockedTownStoresMask(s.screen, s.floorMemory, blockDive);
            CharContext navCc = g.charContext(s.screen);
            float gearKitSurplus = (navMode == NavMode.LEARNED && gear != null && depth > 0)
                    ? g.cachedGearKitSurplus(s.screen, navCc)
                    : Float.NaN;
            s.pendingNav = s.navExecutor.decide(
                    s.screen,
                    s.floorMemory,
                    g.townMemory,
                    navCc,
                    g.actions,
                    g.townActions,
                    g.frozen,
                    s.isOscillating(),
                    autoInven,
                    blockDive,
                    blockedStoresMask,
                    gearKitSurplus);
        } catch (IOException e) {
            s.pendingNav = null;
            g.outcome = "crashed";
            g.cause = e.getMessage();
        }
    }

    /**
     * Decodes one action per slot from the context [P, HIDDEN] and entity memory [P, 96, 64]:
     * re-runs the decoder on the growing key prefix until every slot has produced EOS.
     */
    private int[][] decode(NDManager m, ParameterStore ps, NDArray core, NDArray mem, NDArray memMask, Slot[] slots) {
        int p = slots.length, maxLen = ActionCodec.MAX_LEN;
        int[][] tokens = new int[p][maxLen];
        int[] len = new int[p];
        boolean[] done = new boolean[p];
        ItemActions.Available[] avail = new ItemActions.Available[p];
        int[][] prefix = new int[p][maxLen];
        for (int i = 0; i < p; i++) {
            done[i] = slots[i].game == null || slots[i].pendingNav != null
                    || (dagger != null && slots[i].burstRemaining > 0);
            if (!done[i]) avail[i] = ItemActions.available(slots[i].screen);
        }
        for (int k = 0; k < maxLen; k++) {
            if (allTrue(done)) break;
            long[] in = new long[p * (k + 1)];
            for (int i = 0; i < p; i++) {
                in[i * (k + 1)] = ActionCodec.BOS;
                for (int j = 0; j < k; j++) in[i * (k + 1) + j + 1] = tokens[i][j];
            }
            NDArray logits = policy.decode(ps, core, mem, memMask, m.create(in, new Shape(p, k + 1)), false)
                    .get(":, " + k + ", :");
            float[] l = logits.toFloatArray();
            for (int i = 0; i < p; i++) {
                if (done[i]) continue;
                boolean[] blocked = avail[i].blockedLetters(prefix[i], len[i]);
                if (k == 0 && storeCtrl != null) {
                    blocked = slots[i].game.blockStoreReentry(slots[i].screen, blocked);
                }
                if (k == 0 && (storeCtrl != null || inven != null)) {
                    blocked = slots[i].game.blockTownDive(slots[i].screen, blocked);
                }
                if (k == 0 && navMode != NavMode.OFF) {
                    blocked = slots[i].game.blockUnderLeveledDescent(slots[i].screen, blocked);
                }
                if (gear != null) {
                    blocked = slots[i].game.blockTurnlessGearCmds(slots[i].screen, prefix[i], len[i], blocked);
                }
                if (inven != null) {
                    blocked = slots[i].game.blockTurnlessInvenCmds(slots[i].screen, prefix[i], len[i], blocked);
                }
                blocked = slots[i].game.blockTurnlessTunnelCmds(slots[i].screen, prefix[i], len[i], blocked);
                int t = pick(l, i * ActionCodec.VOCAB, k == 0, avail[i].after(prefix[i], len[i]), blocked,
                        slots[i].game.temperature, slots[i].game.rng);
                if (t == ActionCodec.EOS) {
                    done[i] = true;
                } else {
                    prefix[i][len[i]] = ActionCodec.keyOf(t);
                    tokens[i][len[i]++] = t;
                    if (k == maxLen - 1) {
                        done[i] = true;
                        slots[i].game.truncated++;
                    }
                }
            }
        }
        int[][] keys = new int[p][];
        for (int i = 0; i < p; i++) {
            keys[i] = new int[len[i]];
            for (int j = 0; j < len[i]; j++) keys[i][j] = ActionCodec.keyOf(tokens[i][j]);
        }
        return keys;
    }

    /**
     * Samples a token from logits[off..off+VOCAB): never PAD/BOS/UNK, no EOS as the first token,
     * and item tokens only where an item prompt comes next and only those set in {@code items}
     * (in the pack or with a substitute there; null = none). At such a prompt the letters set in
     * {@code blocked} are not picked either: they name items the traces would name by token.
     */
    private int pick(float[] logits, int off, boolean first, boolean[] items, boolean[] blocked,
            double temp, Random rng) {
        int best = -1;
        double max = Double.NEGATIVE_INFINITY;
        for (int t = 0; t < ActionCodec.VOCAB; t++) {
            if (!allowed(t, first, items, blocked)) continue;
            if (logits[off + t] > max) {
                max = logits[off + t];
                best = t;
            }
        }
        if (temp <= 0) return best;
        double[] w = new double[ActionCodec.VOCAB];
        double sum = 0;
        for (int t = 0; t < ActionCodec.VOCAB; t++) {
            if (!allowed(t, first, items, blocked)) continue;
            w[t] = Math.exp((logits[off + t] - max) / temp);
            sum += w[t];
        }
        double r = rng.nextDouble() * sum;
        for (int t = 0; t < ActionCodec.VOCAB; t++) {
            r -= w[t];
            if (w[t] > 0 && r <= 0) return t;
        }
        return best;
    }

    private static boolean allowed(int token, boolean first, boolean[] items, boolean[] blocked) {
        if (token == ActionCodec.PAD || token == ActionCodec.BOS || token == ActionCodec.UNK) return false;
        if (ActionCodec.isItemToken(token)) return items != null && items[token - ActionCodec.ITEM_TOKEN_BASE];
        if (blocked != null) {
            int key = ActionCodec.keyOf(token);
            if (key >= 0 && key < blocked.length && blocked[key]) return false;
        }
        return !(first && token == ActionCodec.EOS);
    }

    /**
     * Sends one action to a slot's game and updates its record. Runs on a pool thread. Item
     * tokens are resolved to the current letters first; an action whose items can't be found is
     * replaced by Esc.
     */
    private void act(Slot s, int[] action) {
        Game g = s.game;
        if (g == null) return;
        Snapshot preScreen = s.screen;
        if (storeCtrl != null && !s.screen.isDead() && StoreScreen.isRealStore(s.screen)) {
            if (dagger != null) {
                flushBurst(s);
                s.contextRing.clear();
            }
            try {
                handleStore(s);
                if (autoStudy && !s.screen.isDead()) study(s);
                if (autoWield && !s.screen.isDead()) autoWield(s);
            } catch (IOException e) {
                g.outcome = "crashed";
                g.cause = e.getMessage();
            }
            s.stepState.update(preScreen);
            updateNavState(s);
            return;
        }
        if (dagger != null && !s.screen.isDead()) {
            int depth = preScreen.stat(Snapshot.DEPTH);
            boolean inTownOrStore = depth <= 0 || StoreScreen.isRealStore(preScreen) || isHome(preScreen);
            if (inTownOrStore) {
                flushBurst(s);
                s.contextRing.clear();
                if (dagger.unstickAfter() > 0 && g.frozen >= dagger.unstickAfter()) {
                    try {
                        AngbandEnv.OracleResult or = s.env.queryOracle(true);
                        if (or.isOk() || (or.status() == AngbandEnv.OracleStatus.PROMPT && or.keys().length > 0)) {
                            daggerStats.townUnsticks.incrementAndGet();
                            String describedOracle = ActionCodec.describe(or.keys());
                            g.before(s.screen, "[oracle-town-unstick] " + describedOracle);
                            int actionIdx = g.actions;
                            sendBorg(s, g, or.keys(), or.queuedDirection());
                            g.after(s.screen);
                            maybeLogLevelTransition(g, actionIdx, preScreen, s.screen,
                                    "oracle-town-unstick", describedOracle);
                            if (storeCtrl != null && !s.screen.isDead() && StoreScreen.isRealStore(s.screen)) handleStore(s);
                            if (autoStudy && !s.screen.isDead()) study(s);
                            if (autoWield && !s.screen.isDead()) autoWield(s);
                            s.stepState.update(preScreen);
                            updateOutcome(s, g);
                            return;
                        }
                    } catch (IOException e) {
                        g.outcome = "crashed";
                        g.cause = e.getMessage();
                        return;
                    }
                }
            } else {
                if (s.burstRemaining == 0) {
                    s.recordStudentMove(action);
                    BurstTrigger trigger = null;
                    if (dagger.unstickAfter() > 0 && g.frozen >= dagger.unstickAfter()) {
                        trigger = BurstTrigger.STUCK;
                    } else if (s.inDanger && s.dangerCooldown == 0) {
                        trigger = BurstTrigger.DANGER;
                    } else if (s.oscCooldown == 0 && s.isOscillating()) {
                        trigger = BurstTrigger.OSCILLATE;
                    } else if (s.burstCooldown == 0 && dagger.probeProb() > 0
                            && g.rng.nextDouble() < dagger.probeProb()) {
                        trigger = BurstTrigger.PROBE;
                    }
                    if (trigger != null) {
                        s.burstTrigger = trigger;
                        s.burstRemaining = dagger.burstLen();
                        s.burstMaxRemaining = Math.max(dagger.burstLen(), dagger.burstMax());
                        s.burstIsStart = true;
                        s.burstWasDanger = s.inDanger || trigger == BurstTrigger.DANGER;
                        s.burstContext.clear();
                        s.burstContext.addAll(s.contextRing);
                        s.contextRing.clear();
                        s.clearRecentMoves();
                        switch (trigger) {
                            case DANGER -> daggerStats.burstsDanger.incrementAndGet();
                            case STUCK -> daggerStats.burstsStuck.incrementAndGet();
                            case OSCILLATE -> daggerStats.burstsOscillate.incrementAndGet();
                            case PROBE -> daggerStats.burstsProbe.incrementAndGet();
                        }
                    } else {
                        s.recordContext(preScreen, dagger.contextSteps());
                        if (s.burstCooldown > 0) s.burstCooldown--;
                        if (s.dangerCooldown > 0) s.dangerCooldown--;
                        if (s.oscCooldown > 0) s.oscCooldown--;
                    }
                }
                if (s.burstRemaining > 0) {
                    try {
                        boolean wasStart = s.burstIsStart;
                        AngbandEnv.OracleResult or = s.env.queryOracle(wasStart);
                        s.burstIsStart = false;
                        switch (or.status()) {
                            case OK -> daggerStats.oracleOk.incrementAndGet();
                            case PROMPT -> daggerStats.oraclePrompt.incrementAndGet();
                            case SKIP -> daggerStats.oracleSkip.incrementAndGet();
                        }
                        if (wasStart && or.isOk() && action.length > 0) {
                            boolean agree = actionsAgree(preScreen, action, or.keys(), or.queuedDirection());
                            daggerStats.studentTotal.incrementAndGet();
                            if (agree) daggerStats.studentAgree.incrementAndGet();
                            if (s.inDanger) {
                                daggerStats.dangerTotal.incrementAndGet();
                                if (agree) daggerStats.dangerAgree.incrementAndGet();
                            }
                        }
                        boolean canExec = or.isOk()
                                || (or.status() == AngbandEnv.OracleStatus.PROMPT && or.keys().length > 0);
                        if (canExec) {
                            boolean skipGear = gear != null && or.isOk() && isGearMgmtCommand(or.keys());
                            if (skipGear) {
                                daggerStats.gearSkipped.incrementAndGet();
                            }
                            boolean skipHousekeeping = or.isOk() && isBorgHousekeeping(or.keys());
                            if (skipHousekeeping) {
                                daggerStats.housekeepingSkipped.incrementAndGet();
                            }
                            // Only record ESCAPE on PROMPT when --record-prompts is enabled (never single-key 'y').
                            boolean recordPromptEsc = dagger.recordPrompts()
                                    && or.status() == AngbandEnv.OracleStatus.PROMPT
                                    && or.keys().length == 1 && or.keys()[0] == Keys.ESCAPE;
                            boolean recordThis = !skipGear && !skipHousekeeping && !isEscapeSpam(or.keys())
                                    && (or.isOk() || recordPromptEsc);
                            if (recordThis) {
                                s.burstBuf.add(new BurstRec(s.life, preScreen,
                                        ItemActions.stripNoRepeat(or.keys()),
                                        or.isOk() ? or.queuedDirection() : 0));
                            } else {
                                // Break sequence cleanly so an unrecorded executed action never causes a silent state jump.
                                flushBurstRecords(s);
                            }
                            String oracleSource = "oracle-" + s.burstTrigger.name().toLowerCase();
                            String describedOracle = ActionCodec.describe(or.keys());
                            g.before(s.screen, "[" + oracleSource + "] " + describedOracle);
                            int actionIdx = g.actions;
                            sendBorg(s, g, or.keys(), or.isOk() ? or.queuedDirection() : 0);
                            g.after(s.screen);
                            maybeLogLevelTransition(g, actionIdx, preScreen, s.screen, oracleSource, describedOracle);
                            s.stepState.update(preScreen);
                            s.burstRemaining--;
                            s.burstMaxRemaining--;
                            if (s.burstRemaining == 0 && s.burstTrigger == BurstTrigger.DANGER
                                    && s.burstMaxRemaining > 0 && !s.screen.isDead() && isInDanger(s.screen)) {
                                s.burstRemaining = 1;
                            }
                            boolean capReached = dagger.maxRecordsPerGame() > 0
                                    && (s.gameDaggerRecords + s.burstBuf.size()) >= dagger.maxRecordsPerGame();
                            boolean ended = s.burstRemaining <= 0 || capReached || s.screen.isDead()
                                    || s.screen.stat(Snapshot.DEPTH) <= 0
                                    || StoreScreen.isRealStore(s.screen) || isHome(s.screen);
                            if (ended) {
                                flushBurst(s);
                                s.contextRing.clear();
                                if (storeCtrl != null && !s.screen.isDead() && StoreScreen.isRealStore(s.screen)) {
                                    handleStore(s);
                                }
                                if (autoStudy && !s.screen.isDead()) study(s);
                                if (autoInven && !s.screen.isDead()) autoPickup(s);
                                if (autoWield && !s.screen.isDead()) autoWield(s);
                                if (autoInven && !s.screen.isDead()) autoPrunePack(s);
                            }
                            updateOutcome(s, g);
                            return;
                        } else {
                            flushBurst(s);
                            s.contextRing.clear();
                            if (action.length == 0) {
                                s.stepState.update(preScreen);
                                return;
                            }
                        }
                    } catch (IOException e) {
                        flushBurst(s);
                        s.contextRing.clear();
                        g.outcome = "crashed";
                        g.cause = e.getMessage();
                        return;
                    }
                }
            }
        }
        if (s.pendingNav != null && !s.screen.isDead()) {
            NavExecutor.Decision nav = s.pendingNav;
            s.pendingNav = null;
            int[] navKeys = nav.keys();
            String describedNav = ActionCodec.describe(navKeys);
            synchronized (actionCounts) {
                actionCounts.merge(describedNav, 1, Integer::sum);
            }
            g.navActions++;
            g.navSkillCounts[nav.skill().ordinal()]++;
            s.clearRecentMoves();
            g.before(s.screen, "[nav:" + nav.skill().cliName() + "] " + describedNav);
            try {
                int actionIdx = g.actions;
                send(s, g, navKeys);
                g.after(s.screen);
                maybeLogLevelTransition(g, actionIdx, preScreen, s.screen, nav.skill().name(), describedNav);
                if (escapeAfter > 0 && g.unchanged >= escapeAfter && !s.screen.isDead()) {
                    s.screen = s.env.step(Keys.ESCAPE);
                    g.escapes++;
                    g.unchanged = 0;
                }
                if (storeCtrl != null && !s.screen.isDead() && StoreScreen.isRealStore(s.screen)) handleStore(s);
                if (autoStudy && !s.screen.isDead()) study(s);
                if (autoInven && !s.screen.isDead()) autoPickup(s);
                if (autoWield && !s.screen.isDead()) autoWield(s);
                if (autoInven && !s.screen.isDead()) autoPrunePack(s);
            } catch (IOException e) {
                g.outcome = "crashed";
                g.cause = e.getMessage();
                return;
            }
            s.stepState.update(preScreen);
            updateOutcome(s, g);
            updateNavState(s);
            return;
        }
        if (action.length == 0) {
            s.stepState.update(preScreen);
            updateNavState(s);
            return;
        }
        if (navMode != NavMode.OFF) {
            g.tacticalActions++;
            if (dagger == null) {
                s.recordStudentMove(action);
            }
        }
        String described = ActionCodec.describe(action);
        synchronized (actionCounts) {
            actionCounts.merge(described, 1, Integer::sum);
        }
        ItemActions.Resolved resolved = ItemActions.resolve(s.screen, action);
        int[] keys = resolved.keys();
        if (Arrays.stream(action).anyMatch(ItemActions::isItem)) g.itemActions++;
        String gearNote = null;
        boolean blockedByGear = false;
        if (gear != null && resolved.ok()) {
            GearAdjust adj = adjustGearAction(s.screen, action, keys, g);
            if (adj != null) {
                keys = adj.keys;
                gearNote = adj.note;
                if (adj.blocked) {
                    blockedByGear = true;
                    g.gearBlocked++;
                    g.recordGearBlock(s.screen.stat(Snapshot.TURN), adj.blockedCmd);
                } else if (adj.repicked) {
                    g.gearRepicked++;
                }
            }
        }
        if (inven != null && resolved.ok() && !blockedByGear) {
            GearAdjust adj = adjustInvenAction(s.screen, action, keys, g);
            if (adj != null) {
                keys = adj.keys;
                gearNote = adj.note;
                if (adj.blocked) {
                    g.invenBlocked++;
                    g.recordInvenBlock(s.screen.stat(Snapshot.TURN));
                } else if (adj.repicked) {
                    g.gearRepicked++;
                }
            }
        }
        g.before(s.screen, keys == action ? described : described + " -> " + ActionCodec.describe(keys));
        if (!resolved.ok()) {
            g.unresolved++;
            g.note("item not found (" + resolved.note() + "); sending Esc");
            keys = new int[] {Keys.ESCAPE};
        } else if (gearNote != null) {
            g.note(gearNote);
        } else if (resolved.substitutions() > 0) {
            g.substitutions += resolved.substitutions();
            g.spellSubstitutions += resolved.spellSubstitutions();
            g.note("substitute: " + resolved.note());
        }
        try {
            int turnBefore = s.screen.stat(Snapshot.TURN);
            int actionIdx = g.actions;
            String keysDesc = ActionCodec.describe(keys);
            send(s, g, keys);
            // Remember a player-closed door (floorMemory still reflects the
            // pre-action screen here) so NavExecutor never re-opens it on a
            // breeder floor; must run before updateNavState(s) below.
            recordCloseDoor(s, preScreen, turnBefore, keys, 0);
            if (isTunnelCommand(keys) && !s.screen.isDead() && s.screen.stat(Snapshot.TURN) == turnBefore) {
                boolean permRock = s.screen.row(0).toLowerCase().contains("permanent rock");
                g.recordTurnlessTunnel(turnBefore, permRock);
            }
            g.after(s.screen);
            String source = navMode != NavMode.OFF ? NavSkill.TACTICAL.name() : "BC";
            maybeLogLevelTransition(g, actionIdx, preScreen, s.screen, source, keysDesc);
            if (escapeAfter > 0 && g.unchanged >= escapeAfter && !s.screen.isDead()) {
                s.screen = s.env.step(Keys.ESCAPE);
                g.escapes++;
                g.unchanged = 0;
            }
            if (storeCtrl != null && !s.screen.isDead() && StoreScreen.isRealStore(s.screen)) handleStore(s);
            if (autoStudy && !s.screen.isDead()) study(s);
            if (autoInven && !s.screen.isDead()) autoPickup(s);
            if (autoWield && !s.screen.isDead()) autoWield(s);
            if (autoInven && !s.screen.isDead()) autoPrunePack(s);
        } catch (IOException e) {
            g.outcome = "crashed";
            g.cause = e.getMessage();
            return;
        }
        s.stepState.update(preScreen);
        updateOutcome(s, g);
        updateNavState(s);
    }

    private void updateOutcome(Slot s, Game g) {
        if (s.screen.isDead()) {
            g.outcome = "died";
            g.cause = deathCause(s);
        } else if (g.frozen >= stuck) {
            g.outcome = "stuck";
            g.cause = "no game time for " + g.frozen + " actions";
        } else if (g.actions >= maxActions) {
            g.outcome = "limit";
        } else if (dagger != null && dagger.maxRecordsPerGame() > 0 && s.gameDaggerRecords >= dagger.maxRecordsPerGame()) {
            g.outcome = "cap";
        }
    }

    static boolean shouldBlockUnderLeveledDescent(Snapshot s, int actions, int frozen) {
        if (s == null || frozen >= 5) return false;
        if (!DiveReadiness.isUnderLeveledForDescent(s, actions)) return false;
        return !ItemActions.inStore(s) && waitsForCommand(s);
    }

    static final String LEVEL_LOG_HEADER =
            "game\taction\tturn\tevent\tfrom_depth\tto_depth\trace\tclass\tclvl\tskill\tkeys";

    static String formatLevelTransition(int gameId, int action, Snapshot before, Snapshot after,
            String race, String cls, String skill, String keys) {
        if (before == null || after == null || after.isDead()) return null;
        int fromDepth = before.stat(Snapshot.DEPTH);
        int toDepth = after.stat(Snapshot.DEPTH);
        if (fromDepth == toDepth) return null;
        String event = toDepth > fromDepth ? "DESCEND" : "ASCEND";
        return String.format("%d\t%d\t%d\t%s\t%d\t%d\t%s\t%s\t%d\t%s\t%s",
                gameId, action, after.stat(Snapshot.TURN), event, fromDepth, toDepth,
                race == null ? "" : race, cls == null ? "" : cls,
                after.stat(Snapshot.LEV), skill == null ? "" : skill, keys == null ? "" : keys);
    }

    private void maybeLogLevelTransition(Game g, int actionIdx, Snapshot before, Snapshot after,
            String skill, String keys) {
        PrintWriter log = this.levelLog;
        if (log == null) return;
        String line = formatLevelTransition(g.id, actionIdx, before, after, g.race, g.cls, skill, keys);
        if (line != null) {
            synchronized (log) {
                log.println(line);
                log.flush();
            }
        }
    }

    /** Ends an active DAgger burst and flushes its on-policy Borg records with a sequence reset gap. */
    private void flushBurst(Slot s) {
        if (s.burstRemaining > 0 || s.burstTrigger != null) {
            s.burstRemaining = 0;
            s.burstMaxRemaining = 0;
            s.burstIsStart = false;
            if (dagger != null) {
                s.burstCooldown = dagger.burstCooldown();
                if (s.burstTrigger == BurstTrigger.DANGER) {
                    s.dangerCooldown = Math.max(8, dagger.burstCooldown() / 2);
                } else if (s.burstTrigger == BurstTrigger.OSCILLATE) {
                    s.oscCooldown = Math.max(40, dagger.burstCooldown() * 2);
                }
            }
            s.burstTrigger = null;
        }
        flushBurstRecords(s);
    }

    /**
     * Filters and writes the buffered burst segment (plus any preceding student LSTM warm-up
     * context frames) with an explicit sequence reset gap, without ending an active burst.
     */
    private void flushBurstRecords(Slot s) {
        if (s.burstBuf.isEmpty()) {
            s.burstContext.clear();
            return;
        }
        // Drop trivial 1-step non-danger '<' exits from L1 back to Town (Borg town-prep bias).
        boolean dropTrivialClimb = s.burstBuf.size() == 1
                && !s.burstWasDanger
                && s.burstBuf.get(0).snap().stat(Snapshot.DEPTH) == 1
                && s.burstBuf.get(0).keys().length == 1
                && s.burstBuf.get(0).keys()[0] == '<';
        if (dropTrivialClimb) {
            daggerStats.burstsDropped.incrementAndGet();
            s.burstBuf.clear();
            s.burstContext.clear();
            return;
        }
        // Drop bursts where the Borg itself got stuck oscillating back-and-forth (e.g. 2<->8).
        if (isOscillatingBurst(s.burstBuf)) {
            daggerStats.burstsDroppedOsc.incrementAndGet();
            if (dagger != null) {
                s.oscCooldown = Math.max(s.oscCooldown, 60);
                s.burstCooldown = Math.max(s.burstCooldown, 40);
            }
            s.burstBuf.clear();
            s.burstContext.clear();
            return;
        }
        // Drop bursts dominated by futile granite/permanent-rock tunneling.
        if (isTunnelSpamBurst(s.burstBuf)) {
            daggerStats.burstsDroppedTunnel.incrementAndGet();
            if (dagger != null) {
                s.burstCooldown = Math.max(s.burstCooldown, 40);
            }
            s.burstBuf.clear();
            s.burstContext.clear();
            return;
        }
        try {
            // Advance seq by 100 (> BatchLoader.SEQ_RESET_GAP) so LSTM resets cleanly at segment start.
            s.writer.advanceSeq(100);
            long life = s.burstBuf.get(0).life();
            for (Snapshot ctxSnap : s.burstContext) {
                s.writer.writeContext(life, ctxSnap);
                daggerStats.contextWritten.incrementAndGet();
            }
            for (BurstRec rec : s.burstBuf) {
                s.writer.write(rec.life(), rec.snap(), rec.keys(), rec.qdir());
                s.gameDaggerRecords++;
                daggerStats.recordsWritten.incrementAndGet();
            }
            daggerStats.burstsFlushed.incrementAndGet();
        } catch (IOException e) {
            if (s.game != null) {
                s.game.outcome = "crashed";
                s.game.cause = e.getMessage();
            }
        } finally {
            s.burstBuf.clear();
            s.burstContext.clear();
        }
    }

    /** True if a burst's Borg moves contain pathological back-and-forth oscillation (e.g. 2<->8 bounce). */
    static boolean isOscillatingBurst(List<BurstRec> buf) {
        int totalMoves = 0, oppMoves = 0, prevDir = 0;
        for (BurstRec rec : buf) {
            int[] k = rec.keys();
            if (k.length == 1 && k[0] >= '1' && k[0] <= '9' && k[0] != '5') {
                int d = k[0] - '0';
                totalMoves++;
                if (prevDir != 0 && d + prevDir == 10) oppMoves++;
                prevDir = d;
            } else {
                prevDir = 0;
            }
        }
        return oppMoves >= 4 && (oppMoves * 4 >= totalMoves);
    }

    /** True if a burst contains futile or excessive tunneling (e.g. chipping granite/permanent rock). */
    static boolean isTunnelSpamBurst(List<BurstRec> buf) {
        int tunnelCmds = 0, futileMsgs = 0;
        for (BurstRec rec : buf) {
            if (isTunnelCommand(rec.keys())) tunnelCmds++;
            String r0 = rec.snap().row(0).toLowerCase();
            if (r0.contains("chip away futilely") || r0.contains("permanent rock")) futileMsgs++;
        }
        return futileMsgs >= 2 || tunnelCmds >= 6 || (tunnelCmds >= 4 && tunnelCmds * 3 >= buf.size());
    }

    public static boolean isHome(Snapshot s) {
        for (int y = 0; y < 5; y++) {
            String row = s.row(y);
            if (row.contains("Your Home") || row.contains("Home Inventory")) return true;
        }
        return false;
    }

    static boolean isEscapeSpam(int[] keys) {
        if (keys.length < 2) return false;
        for (int k : keys) {
            if (k != Keys.ESCAPE) return false;
        }
        return true;
    }

    /** True if the action starts with a manual gear-management command ('w' wield or 't' take off). */
    public static boolean isGearMgmtCommand(int[] keys) {
        if (keys == null) return false;
        int i = 0;
        while (i < keys.length && (keys[i] == Keys.ESCAPE || keys[i] == Keys.ENTER)) i++;
        return i < keys.length && (keys[i] == 'w' || keys[i] == 't');
    }

    /** True if the action starts with a tunnel command ('T'). */
    static boolean isTunnelCommand(int[] keys) {
        if (keys == null) return false;
        int i = 0;
        while (i < keys.length && (keys[i] == Keys.ESCAPE || keys[i] == Keys.ENTER)) i++;
        return i < keys.length && keys[i] == 'T';
    }

    /**
     * True for Borg-internal ignore/uninscribe housekeeping ({@code k-aa}, {@code }...}, or
     * {@code {...borg ignore...}}) that adds noise to DAgger student policies.
     */
    public static boolean isBorgHousekeeping(int[] keys) {
        if (keys == null) return false;
        int i = 0;
        while (i < keys.length && (keys[i] == Keys.ESCAPE || keys[i] == Keys.ENTER)) i++;
        if (i >= keys.length) return false;
        int k = keys[i];
        if (k == 'k' || k == '}') return true;
        if (k == '{') {
            StringBuilder sb = new StringBuilder(keys.length - i);
            for (int j = i; j < keys.length; j++) {
                if (keys[j] >= 0x20 && keys[j] <= 0x7E) sb.append((char) keys[j]);
            }
            String s = sb.toString();
            return s.contains("borg ignore") || s.contains("org ignore");
        }
        return false;
    }

    private static boolean isInDanger(Snapshot s) {
        int mhp = s.stat(Snapshot.MHP);
        int chp = s.stat(Snapshot.CHP);
        if (mhp > 0 && chp * 2 < mhp) return true;
        return StatusParser.parse(s, new float[StatusParser.COUNT], 0);
    }

    /**
     * Sends an action's keys. The direction digit at the end goes only if the game asks for one
     * (see the class comment). A throw ('v' + inventory letter) is sent in two parts: if the game
     * opened its list of throwing weapons, which has its own letters, '/' switches to the
     * inventory first so the letter picks the item the action names.
     */
    private void send(Slot s, Game g, int[] keys) throws IOException {
        int split = throwLetter(keys);
        if (split > 0) {
            s.screen = s.env.step(Arrays.copyOf(keys, split));
            if (s.screen.row(0).contains("Throwing items")) {
                s.screen = s.env.step('/');
                g.throwSwitches++;
            }
            keys = Arrays.copyOfRange(keys, split, keys.length);
        }
        int last = keys.length > 0 ? keys[keys.length - 1] : 0;
        if (keys.length >= 2 && last >= '1' && last <= '9') {
            s.screen = s.env.step(Arrays.copyOf(keys, keys.length - 1));
            if (asksDirection(s.screen)) {
                s.screen = s.env.step(last);
                g.directionsSent++;
            } else {
                g.directionsDropped++;
                g.note("direction " + (char) last + " not asked for; screen top: " + s.screen.row(0).strip());
            }
        } else if (keys.length > 0) {
            s.screen = s.env.step(keys);
        }
    }

    /**
     * Records a policy-issued {@code c<dir>} close-door command into {@link FloorMemory}
     * (as {@code {'c', dir}} from the decoder, or {@code {'c'}} + queued direction).
     * No-op when navigation is off or the command carries no direction.
     */
    private void recordCloseDoor(Slot s, Snapshot preScreen, int turnBefore, int[] keys, int queuedDir) {
        if (navMode == NavMode.OFF || s == null || s.floorMemory == null || s.screen == null
                || s.screen.isDead() || s.screen.stat(Snapshot.TURN) <= turnBefore) {
            return;
        }
        int dir = FloorMemory.extractCloseDoorDir(preScreen, keys, queuedDir);
        if (dir != 0) {
            s.floorMemory.recordCloseDoor(dir);
        }
    }

    /** Sends raw Borg oracle keys and (if asked) its queued direction. */
    private void sendBorg(Slot s, Game g, int[] keys, int qdir) throws IOException {
        Snapshot pre = s.screen;
        int turnBefore = pre.stat(Snapshot.TURN);
        int[] origKeys = keys;
        int split = throwLetter(keys);
        if (split > 0) {
            s.screen = s.env.step(Arrays.copyOf(keys, split));
            if (s.screen.row(0).contains("Throwing items")) {
                s.screen = s.env.step('/');
                g.throwSwitches++;
            }
            keys = Arrays.copyOfRange(keys, split, keys.length);
        }
        if (keys.length > 0) {
            s.screen = s.env.step(keys);
        }
        if (qdir != 0 && !s.screen.isDead() && asksDirection(s.screen)) {
            s.screen = s.env.step(qdir);
            g.directionsSent++;
        }
        recordCloseDoor(s, pre, turnBefore, origKeys, qdir);
    }

    /** True if the student's symbolic action matches the Borg oracle's symbolized action + queued dir. */
    private static boolean actionsAgree(Snapshot snap, int[] studentSymbolic, int[] oracleKeys, int oracleQdir) {
        int[] oracleSym = ItemActions.symbolize(snap, oracleKeys);
        int[] sTok = new int[ActionCodec.MAX_LEN];
        int[] oTok = new int[ActionCodec.MAX_LEN];
        int sn = ActionCodec.encode(studentSymbolic, 0, sTok, 0);
        int on = ActionCodec.encode(oracleSym, oracleQdir, oTok, 0);
        if (sn <= 0 || on <= 0 || sn != on) return false;
        for (int i = 0; i < sn; i++) {
            if (sTok[i] != oTok[i]) return false;
        }
        return true;
    }

    /** Thread-safe telemetry for On-Policy Expert-Recovery Burst DAgger rollouts. */
    private static final class DaggerStats {
        final AtomicLong oracleOk = new AtomicLong();
        final AtomicLong oraclePrompt = new AtomicLong();
        final AtomicLong oracleSkip = new AtomicLong();
        final AtomicLong recordsWritten = new AtomicLong();
        final AtomicLong studentTotal = new AtomicLong();
        final AtomicLong studentAgree = new AtomicLong();
        final AtomicLong dangerTotal = new AtomicLong();
        final AtomicLong dangerAgree = new AtomicLong();
        final AtomicLong burstsDanger = new AtomicLong();
        final AtomicLong burstsStuck = new AtomicLong();
        final AtomicLong burstsOscillate = new AtomicLong();
        final AtomicLong burstsProbe = new AtomicLong();
        final AtomicLong burstsFlushed = new AtomicLong();
        final AtomicLong burstsDropped = new AtomicLong();
        final AtomicLong burstsDroppedOsc = new AtomicLong();
        final AtomicLong burstsDroppedTunnel = new AtomicLong();
        final AtomicLong townUnsticks = new AtomicLong();
        final AtomicLong gearSkipped = new AtomicLong();
        final AtomicLong housekeepingSkipped = new AtomicLong();
        final AtomicLong contextWritten = new AtomicLong();

        double agreePct() {
            return 100.0 * studentAgree.get() / Math.max(1L, studentTotal.get());
        }

        double dangerAgreePct() {
            return 100.0 * dangerAgree.get() / Math.max(1L, dangerTotal.get());
        }

        String report(long elapsedNanos) {
            long ok = oracleOk.get(), pr = oraclePrompt.get(), sk = oracleSkip.get();
            long tot = Math.max(1L, ok + pr + sk);
            long rec = recordsWritten.get();
            long flushed = burstsFlushed.get();
            double meanLen = rec / (double) Math.max(1L, flushed);
            double rate = rec * 1e9 / Math.max(1L, elapsedNanos);
            return String.format("""
                    DAgger burst-oracle stats:
                      records written : %,d labeled + %,d context (%,.0f rec/s) across %,d flushed bursts (mean %.1f steps, %,d L1->town, %,d osc & %,d tunnel dropped, %,d gear w/t & %,d housekeeping skipped)
                      burst triggers  : danger %,d, stuck %,d, oscillate %,d, probe %,d (town unsticks unrecorded: %,d)
                      oracle status   : OK %,d (%.1f%%), PROMPT %,d (%.1f%%), SKIP %,d (%.1f%%)
                      entry agreement : %.2f%% overall (%,d / %,d), %.2f%% in danger (%,d / %,d)
                    """,
                    rec, contextWritten.get(), rate, flushed, meanLen,
                    burstsDropped.get(), burstsDroppedOsc.get(), burstsDroppedTunnel.get(),
                    gearSkipped.get(), housekeepingSkipped.get(),
                    burstsDanger.get(), burstsStuck.get(), burstsOscillate.get(), burstsProbe.get(), townUnsticks.get(),
                    ok, 100.0 * ok / tot, pr, 100.0 * pr / tot, sk, 100.0 * sk / tot,
                    agreePct(), studentAgree.get(), studentTotal.get(),
                    dangerAgreePct(), dangerAgree.get(), dangerTotal.get());
        }
    }

    /** Index of the inventory letter right after a throw command ('v'), or -1. */
    static int throwLetter(int[] keys) {
        for (ItemActions.Selection x : ItemActions.selections(keys, false)) {
            if (keys[x.command()] == 'v' && x.source() == ItemActions.Source.INVENTORY && x.pos() == x.command() + 1) {
                return x.pos();
            }
        }
        return -1;
    }

    /** Actions to wait after a study attempt that taught nothing (e.g. too dark, no light). */
    private static final int STUDY_RETRY_AFTER = 50;
    private static final int WIELD_RETRY_AFTER = 25;
    private static final float BLOCK_DOWNGRADE_MARGIN = 0.15f;
    private static final int MAX_CONSECUTIVE_GEAR_BLOCKS = 4;
    private static final int CLASS_NECROMANCER = 4;
    private static final int MIN_LIGHT_FUEL_TURNS = 500;
    private static final long NO_FUEL_MASK = 1L << GearProps.flagIndex("NO_FUEL");
    private static final Pattern STUDY = Pattern.compile("Study \\((\\d+)\\)");
    private static final Pattern MENU_LETTER = Pattern.compile("(?<=^|\\s)([a-zA-Z])\\) ");

    record GearAdjust(int[] keys, boolean blocked, boolean repicked, int blockedCmd, String note) {}

    /**
     * Uses {@link GearEvaluator} to improve item-letter resolution for wearable items:
     * <ul>
     *   <li>on {@code w <kind>}: picks the highest-scoring copy of that kind in the pack, appends
     *       the best ring slot if needed, and blocks swaps that do not beat the currently equipped
     *       item (stops downgrades and torch/cloak re-wield loops);</li>
     *   <li>on {@code d <kind>} or store {@code s <kind>} with multiple copies: picks the
     *       lowest-scoring copy so better enchanted/ego/artifact copies are kept.</li>
     * </ul>
     */
    private GearAdjust adjustGearAction(Snapshot sc, int[] symbolic, int[] resolvedKeys, Game g) {
        if (symbolic.length != resolvedKeys.length) return null;
        boolean store = ItemActions.inStore(sc);
        List<ItemActions.Selection> sels = ItemActions.selections(symbolic, store);
        if (sels.isEmpty()) return null;
        boolean allowBlock = !(g.consecutiveGearBlocks >= MAX_CONSECUTIVE_GEAR_BLOCKS
                && sc.stat(Snapshot.TURN) == g.gearBlockTurn);
        ItemCatalog ic = ItemCatalog.get();
        GearCatalog gc = GearCatalog.get();
        ItemActions.Pack pack = ItemActions.Pack.of(sc);

        for (ItemActions.Selection x : sels) {
            int cmd = symbolic[x.command()];
            if (!store && cmd == 't' && x.source() == ItemActions.Source.EQUIPMENT) {
                if (allowBlock) {
                    int eqSlot = equipSlotForLetter(resolvedKeys[x.pos()]);
                    if (eqSlot >= 0 && !(eqSlot == GearProps.EQ_LIGHT && sc.stat(Snapshot.CLASS) == CLASS_NECROMANCER)) {
                        GearItem[] eq = gc.parseEquipment(sc);
                        GearItem worn = eq[eqSlot];
                        if (worn.present && !worn.cursed && !worn.isDigger()) {
                            GearCatalog.CharContext ctx = g.charContext(sc);
                            GearItem empty = GearItem.empty(GearProps.EQUIP_TO_SLOT[eqSlot]);
                            float[] scores = gear.scoreSlot(ctx, eq, eqSlot, List.of(empty, worn));
                            float delta = scores[0] - scores[1];
                            if (delta <= BLOCK_DOWNGRADE_MARGIN) {
                                return new GearAdjust(new int[] {Keys.ESCAPE}, true, false, 't',
                                        String.format("gear-scorer blocked t (%c) %s (delta %+.2f)",
                                                (char) resolvedKeys[x.pos()], worn.raw, delta));
                            }
                        }
                    }
                }
                continue;
            }
            if (x.source() != ItemActions.Source.INVENTORY || !ItemActions.isItem(symbolic[x.pos()])) continue;
            int id = ItemActions.itemId(symbolic[x.pos()]);
            if (!ic.isWearable(id)) continue;
            if (cmd != 'w' && cmd != 'd' && !(store && cmd == 's')) continue;

            List<Integer> letters = pack.findAll(ItemActions.Source.INVENTORY, id);
            if (letters.isEmpty()) continue;

            List<Integer> validLetters = new ArrayList<>();
            List<GearItem> items = new ArrayList<>();
            for (int letter : letters) {
                String line = invLine(sc, letter);
                GearItem gi = line != null ? gc.parse(line) : null;
                if (gi != null) {
                    validLetters.add(letter);
                    items.add(gi);
                }
            }
            if (items.isEmpty()) continue;

            if (cmd == 'w') {
                // Score every matching copy against what's currently worn in its slot.
                // Allow diggers unconditionally; allow unknown ({??}) items only when probing
                // won't cause a large downgrade or ping-pong against auto-wield / artifacts.
                GearItem[] eq = gc.parseEquipment(sc);
                GearCatalog.CharContext ctx = g.charContext(sc);
                int bestIdx = -1;
                GearEvaluator.UpgradeResult bestUp = null;
                boolean hasDigger = false;
                for (int i = 0; i < items.size(); i++) {
                    GearItem gi = items.get(i);
                    if (gi.isDigger()) {
                        hasDigger = true;
                        continue;
                    }
                    GearEvaluator.UpgradeResult up = gear.evaluateUpgrade(ctx, eq, gi, true);
                    if (bestUp == null || up.delta() > bestUp.delta()) {
                        bestUp = up;
                        bestIdx = i;
                    }
                }
                if (bestUp == null || hasDigger) continue;
                GearItem bestItem = items.get(bestIdx);
                int bestLetter = validLetters.get(bestIdx);
                GearItem worn = eq[bestUp.eqSlot()];
                if (allowBlock) {
                    if (bestItem.slot == GearProps.SLOT_LIGHT && worn.present) {
                        boolean curNoFuel = (worn.flags & NO_FUEL_MASK) != 0 || worn.artId > 0;
                        boolean curHasFuel = curNoFuel || worn.fuelTurns >= MIN_LIGHT_FUEL_TURNS;
                        boolean newNoFuel = (bestItem.flags & NO_FUEL_MASK) != 0 || bestItem.artId > 0;
                        boolean newHasFuel = newNoFuel || bestItem.fuelTurns >= MIN_LIGHT_FUEL_TURNS;
                        boolean curSpecial = worn.egoId > 0 || worn.artId > 0;
                        boolean newPlainOrUnknown = bestItem.unknown || (bestItem.egoId == 0 && bestItem.artId == 0);
                        if (curHasFuel && !newHasFuel) {
                            return new GearAdjust(new int[] {Keys.ESCAPE}, true, false, 'w',
                                    String.format("gear-scorer blocked w low-fuel light %s over fueled %s",
                                            bestItem.raw, worn.raw));
                        }
                        if (curHasFuel && curSpecial && newPlainOrUnknown) {
                            return new GearAdjust(new int[] {Keys.ESCAPE}, true, false, 'w',
                                    String.format("gear-scorer blocked w %s over fueled special light %s",
                                            bestItem.raw, worn.raw));
                        }
                    }
                    if (bestItem.unknown) {
                        boolean blockUnknown = worn.present && (worn.artId > 0 || bestUp.delta() <= -Math.min(0.5f, wieldMargin));
                        if (blockUnknown) {
                            return new GearAdjust(new int[] {Keys.ESCAPE}, true, false, 'w',
                                    String.format("gear-scorer blocked w unknown %s over %s (delta %+.2f)",
                                            bestItem.raw, worn.raw, bestUp.delta()));
                        }
                    } else if (bestUp.delta() <= BLOCK_DOWNGRADE_MARGIN) {
                        return new GearAdjust(new int[] {Keys.ESCAPE}, true, false, 'w',
                                String.format("gear-scorer blocked w %s (delta %+.2f)", bestItem.raw, bestUp.delta()));
                    }
                }
                boolean changed = bestLetter != resolvedKeys[x.pos()];
                int[] out = changed ? resolvedKeys.clone() : resolvedKeys;
                out[x.pos()] = bestLetter;
                if (changed) {
                    return new GearAdjust(out, false, true, 0,
                            String.format("gear-scorer picked (%c) %s (delta %+.2f)", (char) bestLetter, bestItem.raw, bestUp.delta()));
                }
            } else if (items.size() > 1) {
                // Drop or sell: when multiple copies share a base kind, pick the lowest-scoring one
                GearItem[] eq = gc.parseEquipment(sc);
                CharContext ctx = g.charContext(sc);
                int worstIdx = 0;
                float worstScore = Float.POSITIVE_INFINITY;
                for (int i = 0; i < items.size(); i++) {
                    GearEvaluator.UpgradeResult up = gear.evaluateUpgrade(ctx, eq, items.get(i), true);
                    if (up.newScore() < worstScore) {
                        worstScore = up.newScore();
                        worstIdx = i;
                    }
                }
                int worstLetter = validLetters.get(worstIdx);
                if (worstLetter != resolvedKeys[x.pos()]) {
                    int[] out = resolvedKeys.clone();
                    out[x.pos()] = worstLetter;
                    // Also update any matching inscription slot earlier in "{<item>...<Enter>d<item>"
                    for (ItemActions.Selection prev : sels) {
                        if (prev.pos() != x.pos() && prev.source() == ItemActions.Source.INVENTORY
                                && symbolic[prev.pos()] == symbolic[x.pos()]) {
                            out[prev.pos()] = worstLetter;
                        }
                    }
                    return new GearAdjust(out, false, true, 0,
                            String.format("gear-scorer %c picked worst (%c) %s (score %+.2f)",
                                    (char) cmd, (char) worstLetter, items.get(worstIdx).raw, worstScore));
                }
            }
        }
        return null;
    }

    /**
     * Policy guard for light-source auto-wielding:
     * <ul>
     *   <li>Necromancers ({@code CLASS_NECROMANCER}) prefer darkness (lit grids raise spell fail).</li>
     *   <li>Never auto-wield a burnt-out fuel light into an empty slot.</li>
     *   <li>Never swap a fueled light for a low-fuel (&lt; {@value #MIN_LIGHT_FUEL_TURNS}) light
     *       (prevents {@code Wooden Torch <-> Wooden Torch of Brightness} ping-pong).</li>
     *   <li>Never swap a fueled light for a plain fuel light, or churn same-base fuel lights while
     *       the equipped light still has fuel unless upgrading plain -&gt; ego/artifact.</li>
     * </ul>
     */
    static boolean allowAutoWieldLight(int cls, GearItem curLight, GearItem gi) {
        if (cls == CLASS_NECROMANCER) return false;
        boolean giNoFuel = (gi.flags & NO_FUEL_MASK) != 0 || gi.artId > 0;
        boolean giHasFuel = giNoFuel || gi.fuelTurns >= MIN_LIGHT_FUEL_TURNS;
        if (!curLight.present) {
            return giNoFuel || gi.fuelTurns > 0;
        }
        boolean curNoFuel = (curLight.flags & NO_FUEL_MASK) != 0 || curLight.artId > 0;
        boolean curHasFuel = curNoFuel || curLight.fuelTurns >= MIN_LIGHT_FUEL_TURNS;
        if (curHasFuel && !giHasFuel) return false;
        boolean curPlain = curLight.egoId == 0 && curLight.artId == 0;
        boolean giPlain = gi.egoId == 0 && gi.artId == 0;
        if (giPlain && curHasFuel) return false;
        boolean sameBaseFuel = curLight.kindId == gi.kindId && !curNoFuel && !giNoFuel;
        if (sameBaseFuel && curHasFuel && !(curPlain && !giPlain)) return false;
        return true;
    }

    /** Score delta required to override P2 auto-wield safety guards (MSP drop, burden speed loss, heavy wield). */
    static final float EMERGENCY_WIELD_MARGIN = 8.0f;

    /** Lower auto-wield threshold (P6.2) when a candidate adds a missing critical survival flag or resist. */
    static final float SURVIVAL_WIELD_MARGIN = 0.30f;

    /** Cap on per-game probed {@code {??}} item keys to bound memory. */
    static final int MAX_PROBED_UNKNOWN = 512;

    private static final long CRITICAL_SURVIVAL_FLAGS =
            (1L << GearProps.flagIndex("FREE_ACT"))
            | (1L << GearProps.flagIndex("SEE_INVIS"))
            | (1L << GearProps.flagIndex("PROT_CONF"))
            | (1L << GearProps.flagIndex("PROT_BLIND"))
            | (1L << GearProps.flagIndex("HOLD_LIFE"))
            | (1L << GearProps.flagIndex("TELEPATHY"));
    private static final long RES_POIS_MASK = 1L << GearProps.elemIndex("POIS");
    private static final long BASE4_RES_MASK =
            (1L << GearProps.elemIndex("ACID"))
            | (1L << GearProps.elemIndex("ELEC"))
            | (1L << GearProps.elemIndex("FIRE"))
            | (1L << GearProps.elemIndex("COLD"));

    /**
     * Computes the effective auto-wield delta threshold (P6.2): {@code 0.0f} for an empty target
     * slot, {@code min(wieldMargin, 0.30f)} when {@code cand} adds a critical survival flag
     * ({@code FREE_ACT}, {@code SEE_INVIS}, {@code PROT_CONF}, {@code PROT_BLIND},
     * {@code HOLD_LIFE}, {@code TELEPATHY}) or resist ({@code rPois}, or base-4
     * {@code rAcid/rElec/rFire/rCold} at {@code max(depth, maxDepth) >= 10}) not currently covered
     * by {@code eq} + racial/class intrinsics, and {@code wieldMargin} otherwise.
     */
    static float effectiveWieldMargin(CharContext ctx, GearItem[] eq, int eqSlot,
            GearItem cand, float wieldMargin) {
        if (eq[eqSlot] == null || !eq[eqSlot].present) return 0.0f;
        if (cand == null || !cand.present) return wieldMargin;

        long curFlags = CombatCalc.intrinsicFlagMask(ctx.race(), ctx.cls(), ctx.clvl());
        long curRes = CombatCalc.intrinsicResMask(ctx.race(), ctx.cls());
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) {
            GearItem g = eq[i];
            if (g == null || !g.present) continue;
            curFlags |= g.flags;
            for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) {
                if (g.resists[e] >= 1) curRes |= 1L << e;
            }
        }

        if ((cand.flags & CRITICAL_SURVIVAL_FLAGS & ~curFlags) != 0L) {
            return Math.min(wieldMargin, SURVIVAL_WIELD_MARGIN);
        }
        long candRes = 0L;
        for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) {
            if (cand.resists[e] >= 1) candRes |= 1L << e;
        }
        long wantedRes = RES_POIS_MASK | (Math.max(ctx.depth(), ctx.maxDepth()) >= 10 ? BASE4_RES_MASK : 0L);
        if ((candRes & wantedRes & ~curRes) != 0L) {
            return Math.min(wieldMargin, SURVIVAL_WIELD_MARGIN);
        }
        return wieldMargin;
    }

    /** True if {@link Snapshot#MONLIST} reports any visible monster (or hallucination). */
    public static boolean hasVisibleMonsters(Snapshot s) {
        String row0 = s.panelRow(Snapshot.MONLIST, 0).strip();
        return !row0.isEmpty() && !row0.startsWith("You can see no monsters");
    }

    static String itemKey(GearItem gi) {
        return gi.kindId + ":" + gi.egoId + ":" + gi.artId;
    }

    static String unknownProbeKey(GearItem gi) {
        String cleanRaw = gi.raw != null ? gi.raw.replace("{??}", "").replaceAll("\\s+", " ").trim() : "";
        return gi.slot + ":" + gi.kindId + ":" + gi.egoId + ":" + gi.artId
                + ":" + gi.toHit + ":" + gi.toDam + ":" + gi.baseAc + ":" + gi.toAc
                + ":" + Math.round(gi.weightLb * 10f) + ":" + cleanRaw;
    }

    /**
     * Hard safety guard for proactive {@link #autoWield} swaps (P2): blocks auto-wielding an item
     * that drops a caster's maximum SP (via armor weight exceeding {@code spell_weight} or losing
     * casting stat), worsens burden speed penalty ({@code < 0} speed), or triggers heavy-weapon /
     * heavy-bow penalties, unless {@code delta} exceeds {@link #EMERGENCY_WIELD_MARGIN}.
     */
    static boolean allowAutoWieldEquipment(CharContext ctx, GearItem[] eq, int eqSlot,
            GearItem cand, float delta, float wieldMargin) {
        if (cand == null || !cand.present) return false;
        float emergencyMargin = Math.max(EMERGENCY_WIELD_MARGIN, wieldMargin * 6.0f);
        if (delta >= emergencyMargin) return true;

        GearItem worn = eq[eqSlot];
        CharContext baseCtx = GearFeatureEncoder.stripWornFromContext(ctx, worn, 0f);
        int curStrInd = CombatCalc.statIndex(CombatCalc.baseStat(ctx, CombatCalc.STAT_STR));
        int newStrInd = CombatCalc.statIndex(CombatCalc.baseStat(baseCtx, CombatCalc.STAT_STR)
                + cand.mods[CombatCalc.STAT_STR]);

        // 1. Caster MSP drop / armor weight encumbrance guard
        if (CombatCalc.isCaster(ctx.cls())) {
            int curArmorWgt = CombatCalc.totalArmorWeightTenths(eq);
            int slot = GearProps.EQUIP_TO_SLOT[eqSlot];
            int wornArmorWgt = (worn.present && CombatCalc.isArmorSlot(slot))
                    ? Math.max(0, Math.round(worn.weightLb * 10f)) : 0;
            int candArmorWgt = CombatCalc.isArmorSlot(slot)
                    ? Math.max(0, Math.round(cand.weightLb * 10f)) : 0;
            int newArmorWgt = curArmorWgt - wornArmorWgt + candArmorWgt;
            int curLoss = CombatCalc.calcArmorManaLoss(ctx.cls(), curArmorWgt);
            int newLoss = CombatCalc.calcArmorManaLoss(ctx.cls(), newArmorWgt);
            int spellStat = CombatCalc.classSpellStat(ctx.cls());
            int curSpInd = CombatCalc.statIndex(CombatCalc.baseStat(ctx, spellStat));
            int newSpInd = CombatCalc.statIndex(CombatCalc.baseStat(baseCtx, spellStat) + cand.mods[spellStat]);
            int curMsp = CombatCalc.calcNetMsp(ctx.cls(), ctx.clvl(), curSpInd, curArmorWgt);
            int newMsp = CombatCalc.calcNetMsp(ctx.cls(), ctx.clvl(), newSpInd, newArmorWgt);
            if (newMsp < curMsp || newLoss > curLoss) {
                return false;
            }
        }

        // 2. Over-burden speed penalty guard (both immediate -STR and steady-state weight increase)
        if (ctx.burdenLb() > 0f) {
            int curTotalWgt = Math.max(0, Math.round(ctx.burdenLb() * 10f));
            int curImmPen = CombatCalc.burdenSpeedPenalty(curTotalWgt, curStrInd);
            int newImmPen = CombatCalc.burdenSpeedPenalty(curTotalWgt, newStrInd);
            if (newImmPen > curImmPen && newImmPen > 0) return false;

            int keepCandWgt = Math.max(0, Math.round((ctx.burdenLb() - (worn.present ? worn.weightLb : 0f)) * 10f));
            int keepWornWgt = Math.max(0, Math.round((ctx.burdenLb() - cand.weightLb) * 10f));
            int curSteadyPen = CombatCalc.burdenSpeedPenalty(keepWornWgt, curStrInd);
            int newSteadyPen = CombatCalc.burdenSpeedPenalty(keepCandWgt, newStrInd);
            if (newSteadyPen > curSteadyPen && newSteadyPen > 0) return false;
        }

        // 3. Heavy weapon / heavy bow guard
        if (ctx.hasSidebarStats()) {
            if (eqSlot == GearProps.EQ_WEAPON) {
                boolean curHeavy = worn.present && CombatCalc.isHeavyWield(curStrInd, worn.weightLb);
                if (!curHeavy && CombatCalc.isHeavyWield(newStrInd, cand.weightLb)) return false;
            } else if (eqSlot == GearProps.EQ_BOW) {
                boolean curHeavy = worn.present && CombatCalc.isHeavyShoot(curStrInd, worn.weightLb);
                if (!curHeavy && CombatCalc.isHeavyShoot(newStrInd, cand.weightLb)) return false;
            } else {
                GearItem wep = eq[GearProps.EQ_WEAPON];
                if (wep.present && !CombatCalc.isHeavyWield(curStrInd, wep.weightLb)
                        && CombatCalc.isHeavyWield(newStrInd, wep.weightLb)) {
                    return false;
                }
            }
        }
        return true;
    }

    /** Outcome of scanning a snapshot for an auto-wield upgrade or safe {@code {??}} probe candidate. */
    record AutoWieldCandidate(int letter, int eqSlot, GearItem item, GearItem prevEq, float delta,
            boolean probe, boolean twoSlot) {
        AutoWieldCandidate(int letter, int eqSlot, GearItem item, GearItem prevEq, float delta) {
            this(letter, eqSlot, item, prevEq, delta, false, false);
        }
    }

    /**
     * Batch gear-upgrade evaluator hook (implemented by {@link GearEvaluator#evaluateUpgradesBatch})
     * so auto-wield state gating and cooldown logic can be unit-tested without loading a neural net.
     */
    @FunctionalInterface
    interface UpgradeBatchEvaluator {
        GearEvaluator.UpgradeResult[] evaluate(CharContext ctx, GearItem[] eq, List<GearItem> candidates, boolean inPack);
    }

    /**
     * 2-slot joint swap evaluator hook (implemented by {@link GearEvaluator#evaluateBestTwoSlotUpgrade})
     * for unit testing without loading a neural net.
     */
    @FunctionalInterface
    interface TwoSlotSwapEvaluator {
        GearEvaluator.TwoSlotUpgrade evaluate(CharContext ctx, GearItem[] eq, List<GearItem> candidates,
                GearEvaluator.UpgradeResult[] singleResults, boolean inPack, float minJointDelta,
                GearEvaluator.TwoSlotStepFilter filter);
    }

    /**
     * Per-game state gate for {@link #autoWield}: skips re-scanning pack items and invoking
     * {@link GearEvaluator} when inventory panel, equipment panel, and character context are
     * unchanged since the last completed no-upgrade check and no action-count cooldown has expired.
     */
    static final class AutoWieldState {
        private Snapshot lastSnap;
        private CharContext lastCtx;
        private int nextCooldownExpiry = Integer.MAX_VALUE;
        private boolean valid;

        void invalidate() {
            valid = false;
            lastSnap = null;
            lastCtx = null;
            nextCooldownExpiry = Integer.MAX_VALUE;
        }

        boolean canSkip(Snapshot sc, CharContext ctx, int actions) {
            if (!valid) return false;
            if (actions >= nextCooldownExpiry) return false;
            if (!sc.samePanelChars(Snapshot.INVEN, lastSnap)) return false;
            if (!sc.samePanelChars(Snapshot.EQUIP, lastSnap)) return false;
            return ctx.equals(lastCtx);
        }

        void recordNoUpgrade(Snapshot sc, CharContext ctx, int earliestCooldownExpiry) {
            this.lastSnap = sc;
            this.lastCtx = ctx;
            this.nextCooldownExpiry = earliestCooldownExpiry;
            this.valid = true;
        }
    }

    /**
     * Convenience overload without 2-slot lookahead or {@code {??}} probing (used by existing unit tests).
     */
    static AutoWieldCandidate selectAutoWieldCandidate(
            Snapshot sc,
            CharContext ctx,
            int actions,
            int nextWieldAt,
            int[] lastAutoWieldAction,
            String[] recentlyRemovedKey,
            float wieldMargin,
            AutoWieldState cache,
            UpgradeBatchEvaluator evaluator) {
        return selectAutoWieldCandidate(sc, ctx, actions, nextWieldAt, lastAutoWieldAction,
                recentlyRemovedKey, null, null, wieldMargin, cache, evaluator, null);
    }

    /**
     * Checks early-return guards, consults {@code cache}, batch-evaluates eligible pack wearable
     * candidates via {@code evaluator} with adaptive survival-lock margins (P6.2), falls back to
     * 2-slot joint swap lookahead via {@code twoSlotEvaluator}, and finally considers a safe
     * once-per-item {@code {??}} rune probe (P4.1) when full HP and no visible monsters.
     */
    static AutoWieldCandidate selectAutoWieldCandidate(
            Snapshot sc,
            CharContext ctx,
            int actions,
            int nextWieldAt,
            int[] lastAutoWieldAction,
            String[] recentlyRemovedKey,
            String[] probeReturnKey,
            Set<String> probedUnknownGear,
            float wieldMargin,
            AutoWieldState cache,
            UpgradeBatchEvaluator evaluator,
            TwoSlotSwapEvaluator twoSlotEvaluator) {
        if (actions < nextWieldAt || !waitsForCommand(sc) || ItemActions.inStore(sc)) return null;
        if (sc.stat(Snapshot.CHP) * 2 < sc.stat(Snapshot.MHP)) return null;
        if (cache.canSkip(sc, ctx, actions)) return null;

        GearCatalog gc = GearCatalog.get();
        GearItem[] eq = gc.parseEquipment(sc);
        int cls = ctx.cls();

        List<GearItem> candidates = new ArrayList<>();
        int[] candLetters = new int[Snapshot.ROWS];
        List<GearItem> unknownCandidates = new ArrayList<>();
        int[] unknownLetters = new int[Snapshot.ROWS];

        for (int y = 1; y < Snapshot.ROWS; y++) {
            String r = sc.panelRow(Snapshot.INVEN, y);
            char c = r.charAt(0);
            if (r.charAt(1) != ')' || c >= 128 || !Character.isLetter(c)) continue;
            GearItem gi = gc.parse(r.substring(3));
            if (gi == null || gi.cursed || gi.isDigger()) continue;
            if (gi.slot == GearProps.SLOT_LIGHT && !allowAutoWieldLight(cls, eq[GearProps.EQ_LIGHT], gi)) {
                continue;
            }
            if (gi.unknown) {
                if (probedUnknownGear != null && probedUnknownGear.size() < MAX_PROBED_UNKNOWN
                        && !probedUnknownGear.contains(unknownProbeKey(gi))) {
                    unknownLetters[unknownCandidates.size()] = c;
                    unknownCandidates.add(gi);
                }
                continue;
            }
            candLetters[candidates.size()] = c;
            candidates.add(gi);
        }

        int earliestCooldownExpiry = Integer.MAX_VALUE;
        GearEvaluator.UpgradeResult[] results = null;

        // Pass 1: 1-slot known upgrades (with adaptive survival-lock margin & probe swap-back)
        if (!candidates.isEmpty()) {
            results = evaluator.evaluate(ctx, eq, candidates, true);

            int bestLetter = 0;
            GearItem bestItem = null;
            GearEvaluator.UpgradeResult bestUp = null;

            for (int i = 0; i < candidates.size(); i++) {
                GearEvaluator.UpgradeResult up = results[i];
                if (up == null) continue;
                GearItem gi = candidates.get(i);
                int eqSlot = up.eqSlot();
                String giKey = itemKey(gi);
                boolean isProbeReturn = probeReturnKey != null && giKey.equals(probeReturnKey[eqSlot]);
                float threshold = isProbeReturn
                        ? 0.0f
                        : effectiveWieldMargin(ctx, eq, eqSlot, gi, wieldMargin);

                // Prevent A<->B auto-wield oscillation on the same slot (skip cooldown for immediate probe return)
                boolean slotCooldown = !isProbeReturn && actions - lastAutoWieldAction[eqSlot] < 20;
                boolean removedCooldown = !isProbeReturn && giKey.equals(recentlyRemovedKey[eqSlot])
                        && actions - lastAutoWieldAction[eqSlot] < 250;
                if (slotCooldown || removedCooldown) {
                    if (up.delta() > threshold
                            && allowAutoWieldEquipment(ctx, eq, eqSlot, gi, up.delta(), wieldMargin)) {
                        int readyAt = removedCooldown
                                ? lastAutoWieldAction[eqSlot] + 250
                                : lastAutoWieldAction[eqSlot] + 20;
                        if (readyAt < earliestCooldownExpiry) {
                            earliestCooldownExpiry = readyAt;
                        }
                    }
                    continue;
                }

                if (up.delta() > threshold
                        && allowAutoWieldEquipment(ctx, eq, eqSlot, gi, up.delta(), wieldMargin)
                        && (bestUp == null || up.delta() > bestUp.delta())) {
                    bestUp = up;
                    bestItem = gi;
                    bestLetter = candLetters[i];
                }
            }

            if (bestItem != null) {
                cache.invalidate();
                int eqSlot = bestUp.eqSlot();
                return new AutoWieldCandidate(bestLetter, eqSlot, bestItem, eq[eqSlot], bestUp.delta());
            }

            // Pass 2: 2-slot joint swap lookahead (only when no 1-slot upgrade fired and >= 2 candidates)
            if (twoSlotEvaluator != null && candidates.size() >= 2) {
                float minJointDelta = 2.0f * wieldMargin;
                GearEvaluator.TwoSlotStepFilter stepFilter = (step, stepCtx, stepEq, candIdx, eqSlot, gi, delta) -> {
                    String giKey = itemKey(gi);
                    if (actions - lastAutoWieldAction[eqSlot] < 20) return false;
                    if (giKey.equals(recentlyRemovedKey[eqSlot])
                            && actions - lastAutoWieldAction[eqSlot] < 250) {
                        return false;
                    }
                    if (step == 1) {
                        // Intermediate state must genuinely pass safety guards (no emergency override)
                        return allowAutoWieldEquipment(stepCtx, stepEq, eqSlot, gi, Math.min(delta, 0f), wieldMargin);
                    }
                    // Step 2 must fire cleanly as a 1-slot upgrade on the next turn
                    float step2Threshold = effectiveWieldMargin(stepCtx, stepEq, eqSlot, gi, wieldMargin);
                    return delta > step2Threshold
                            && allowAutoWieldEquipment(stepCtx, stepEq, eqSlot, gi, delta, wieldMargin);
                };
                GearEvaluator.TwoSlotUpgrade two = twoSlotEvaluator.evaluate(
                        ctx, eq, candidates, results, true, minJointDelta, stepFilter);
                if (two != null) {
                    cache.invalidate();
                    GearItem step1Item = candidates.get(two.candIndexA());
                    int eqSlotA = two.eqSlotA();
                    return new AutoWieldCandidate(candLetters[two.candIndexA()], eqSlotA,
                            step1Item, eq[eqSlotA], two.jointDelta(), false, true);
                }
            }
        }

        // Pass 3: Safe once-per-item {??} wearable rune probing (P4.1)
        boolean hasDeferredProbe = false;
        if (!unknownCandidates.isEmpty()) {
            boolean safeToProbe = sc.stat(Snapshot.MHP) > 0
                    && sc.stat(Snapshot.CHP) >= sc.stat(Snapshot.MHP)
                    && !hasVisibleMonsters(sc);
            if (!safeToProbe) {
                hasDeferredProbe = true;
            } else {
                for (int i = 0; i < unknownCandidates.size(); i++) {
                    GearItem gi = unknownCandidates.get(i);
                    int eqSlot = probeTargetSlot(gi, eq);
                    if (eqSlot < 0) continue;
                    if (actions - lastAutoWieldAction[eqSlot] < 20) {
                        int readyAt = lastAutoWieldAction[eqSlot] + 20;
                        if (readyAt < earliestCooldownExpiry) earliestCooldownExpiry = readyAt;
                        continue;
                    }
                    if (!allowAutoWieldEquipment(ctx, eq, eqSlot, gi, 0.0f, wieldMargin)) continue;
                    cache.invalidate();
                    return new AutoWieldCandidate(unknownLetters[i], eqSlot, gi, eq[eqSlot], 0.0f, true, false);
                }
            }
        }

        if (!hasDeferredProbe) {
            cache.recordNoUpgrade(sc, ctx, earliestCooldownExpiry);
        }
        return null;
    }

    /** Picks a safe non-artifact, non-cursed equipment slot for probing a {@code {??}} item, or -1 if none. */
    private static int probeTargetSlot(GearItem gi, GearItem[] eq) {
        if (gi.slot == GearProps.SLOT_RING) {
            if (!eq[GearProps.EQ_RIGHT].present) return GearProps.EQ_RIGHT;
            if (!eq[GearProps.EQ_LEFT].present) return GearProps.EQ_LEFT;
            if (eq[GearProps.EQ_RIGHT].artId == 0 && !eq[GearProps.EQ_RIGHT].cursed) return GearProps.EQ_RIGHT;
            if (eq[GearProps.EQ_LEFT].artId == 0 && !eq[GearProps.EQ_LEFT].cursed) return GearProps.EQ_LEFT;
            return -1;
        }
        int eqSlot = GearProps.primaryEquipSlot(gi.slot);
        if (eqSlot < 0) return -1;
        GearItem worn = eq[eqSlot];
        if (worn.present && (worn.artId > 0 || worn.cursed)) return -1;
        return eqSlot;
    }

    /**
     * Proactively wields a known, non-cursed, non-digger wearable item from the pack when it
     * clearly beats what is currently equipped ({@code delta > effectiveWieldMargin}), executes
     * Step 1 of a qualifying 2-slot joint swap, or safely probes an unprobed {@code {??}} item
     * once when at full HP with no visible monsters. Mirrors {@link #study(Slot)}.
     */
    private void autoWield(Slot s) throws IOException {
        Game g = s.game;
        Snapshot sc = s.screen;
        if (g.actions < g.nextWieldAt || !waitsForCommand(sc) || ItemActions.inStore(sc)) return;
        if (sc.stat(Snapshot.CHP) * 2 < sc.stat(Snapshot.MHP)) return;

        AutoWieldCandidate cand = selectAutoWieldCandidate(
                sc, g.charContext(sc), g.actions, g.nextWieldAt,
                g.lastAutoWieldAction, g.recentlyRemovedKey, g.probeReturnKey, g.probedUnknownGear,
                wieldMargin, g.autoWieldState,
                gear::evaluateUpgradesBatch, gear::evaluateBestTwoSlotUpgrade);
        if (cand == null) {
            Arrays.fill(g.probeReturnKey, null);
            return;
        }

        int eqSlot = cand.eqSlot();
        int bestLetter = cand.letter();
        GearItem bestItem = cand.item();
        GearItem prevEq = cand.prevEq();
        if (cand.probe() && g.probedUnknownGear.size() < MAX_PROBED_UNKNOWN) {
            g.probedUnknownGear.add(unknownProbeKey(bestItem));
        }

        int turnBefore = sc.stat(Snapshot.TURN);
        StringBuilder keys = new StringBuilder().append('w').append((char) bestLetter);
        sc = s.env.step('w', bestLetter);
        if (sc.row(0).contains("Replace which ring")) {
            char ringLetter = GearProps.EQUIP_LETTERS[eqSlot];
            keys.append(ringLetter);
            sc = s.env.step(ringLetter);
        }
        if (!waitsForCommand(sc) && !sc.isDead() && sc.row(0).matches(".*(which|Really|Inven:|Equip:|ESC).*")) {
            keys.append("<Esc>");
            sc = s.env.step(Keys.ESCAPE);
        }
        s.screen = sc;
        g.observe(sc);
        if (sc.stat(Snapshot.TURN) != turnBefore) {
            g.autoWielded++;
            if (cand.probe()) {
                // Do NOT lock out prevEq with recentlyRemovedKey or slot cooldown so autoWield
                // can immediately restore prevEq on the next turn if the probed item turns out worse.
                g.recentlyRemovedKey[eqSlot] = null;
                g.probeReturnKey[eqSlot] = prevEq.present ? itemKey(prevEq) : null;
                String note = String.format("auto-probe {??} %s [slot %d] (%s over %s): %s",
                        keys, eqSlot, bestItem.raw, prevEq.raw, sc.row(0).strip());
                g.note(note);
                g.recordAutoWield(sc.stat(Snapshot.DEPTH), note);
            } else {
                g.probeReturnKey[eqSlot] = null;
                g.lastAutoWieldAction[eqSlot] = g.actions;
                g.recentlyRemovedKey[eqSlot] = prevEq.present ? itemKey(prevEq) : null;
                String tag = cand.twoSlot() ? "auto-wield 2-slot-step1" : "auto-wield";
                String note = String.format("%s %s [slot %d] (%s -> replaced %s, delta %+.2f): %s",
                        tag, keys, eqSlot, bestItem.raw, prevEq.raw, cand.delta(), sc.row(0).strip());
                g.note(note);
                g.recordAutoWield(sc.stat(Snapshot.DEPTH), note);
            }
        } else {
            g.probeReturnKey[eqSlot] = null;
            g.nextWieldAt = g.actions + WIELD_RETRY_AFTER;
            g.note(String.format("auto-wield %s did not equip (%s): %s", keys, bestItem.raw, sc.row(0).strip()));
        }
    }

    private static final int MAX_STORE_TX = 25;

    /**
     * Handles an entire visit to a real store using {@link StoreController} (Module B) + optional
     * {@link InvenEvaluator} (Module C) + {@link TownMemory}: repeatedly chooses {@code BUY},
     * {@code SELL}, or {@code LEAVE}, executes exact Angband 4.2 store prompts, and exits cleanly.
     */
    private void handleStore(Slot s) throws IOException {
        Game g = s.game;
        Snapshot sc = s.screen;
        GearCatalog gc = GearCatalog.get();
        g.storeVisits++;
        int firstStoreType = StoreScreen.parseStoreType(sc);
        int goldBeforeVisit = sc.stat(Snapshot.AU);
        if (firstStoreType == StoreScreen.STORE_GENERAL) {
            g.generalStoreVisitsThisTown++;
        }
        for (int tx = 0; tx < MAX_STORE_TX && !sc.isDead(); tx++) {
            StoreScreen store = StoreScreen.parse(sc);
            if (store == null) break;
            g.townMemory.recordStoreObservation(store, sc.stat(Snapshot.TURN));
            GearItem[] eq = gc.parseEquipment(sc);
            CharContext ctx = g.charContext(sc);
            long spellMask = InvenCatalog.parseSpellCapMask(sc);
            int statusMask = InvenCatalog.parseStatusMask(sc);
            StoreController.Decision dec = storeCtrl.choose(
                    store, eq, ctx, gear, inven, g.townMemory, spellMask, statusMask, leaveBias);
            if (dec.action() == StoreController.Action.LEAVE) {
                g.note(String.format("store-ctrl [%s]: %s", StoreScreen.STORE_NAMES[store.storeType], dec));
                break;
            }
            int goldBefore = sc.stat(Snapshot.AU);
            String invBefore = sc.panelText(Snapshot.INVEN);
            if (dec.action() == StoreController.Action.BUY) {
                StoreScreen.Ware boughtWare = dec.index() >= 0 && dec.index() < store.wares.size()
                        ? store.wares.get(dec.index()) : null;
                int boughtId = boughtWare != null ? boughtWare.itemId() : -1;
                GearItem boughtGear = boughtWare != null ? boughtWare.gear() : null;
                sc = s.env.step(dec.letter(), 'p');
                for (int p = 0; p < 3 && StoreScreen.isRealStore(sc); p++) {
                    String r0 = sc.row(0);
                    if (r0.contains("Quantity") || r0.contains("Buy ") || r0.contains("accept")) {
                        sc = s.env.step(Keys.ENTER);
                    } else {
                        break;
                    }
                }
                if (sc.row(0).contains("Quantity") || sc.row(0).contains("accept") || sc.row(0).contains("ESC")) {
                    sc = s.env.step(Keys.ESCAPE);
                }
                boolean changed = sc.stat(Snapshot.AU) != goldBefore || !sc.panelText(Snapshot.INVEN).equals(invBefore);
                g.note(String.format("store-ctrl [%s]: %s -> %s (%s)",
                        StoreScreen.STORE_NAMES[store.storeType], dec, changed ? "ok" : "no-op", sc.row(0).strip()));
                s.screen = sc;
                g.observe(sc);
                if (!changed) break;
                g.storeBuys++;
                g.townMemory.recordBuy(boughtId, boughtGear);
            } else {
                int soldId = dec.index() >= 0 && dec.index() < store.inven.size()
                        ? store.inven.get(dec.index()).itemId() : -1;
                sc = s.env.step('s', dec.letter());
                for (int p = 0; p < 3 && StoreScreen.isRealStore(sc); p++) {
                    String r0 = sc.row(0);
                    if (r0.contains("Quantity") || r0.contains("Sell ") || r0.contains("Give ") || r0.contains("accept")) {
                        sc = s.env.step(Keys.ENTER);
                    } else {
                        break;
                    }
                }
                if (sc.row(0).contains("Sell which") || sc.row(0).contains("Give which")
                        || sc.row(0).contains("Quantity") || sc.row(0).contains("accept") || sc.row(0).contains("ESC")) {
                    sc = s.env.step(Keys.ESCAPE);
                }
                boolean changed = sc.stat(Snapshot.AU) != goldBefore || !sc.panelText(Snapshot.INVEN).equals(invBefore);
                g.note(String.format("store-ctrl [%s]: %s -> %s (%s)",
                        StoreScreen.STORE_NAMES[store.storeType], dec, changed ? "ok" : "no-op", sc.row(0).strip()));
                s.screen = sc;
                g.observe(sc);
                if (!changed) break;
                g.storeSells++;
                g.townMemory.recordSell(soldId);
            }
        }
        StoreScreen finalStore = StoreScreen.parse(sc);
        if (finalStore != null) {
            g.townMemory.recordStoreObservation(finalStore, sc.stat(Snapshot.TURN));
        }
        for (int e = 0; e < 4 && StoreScreen.isRealStore(sc) && !sc.isDead(); e++) {
            sc = s.env.step(Keys.ESCAPE);
        }
        s.screen = sc;
        g.observe(sc);
        g.markStoreExited(sc);
        if (s.navExecutor != null && firstStoreType >= 0) {
            s.navExecutor.onStoreVisited(firstStoreType, goldBeforeVisit, sc.stat(Snapshot.AU), g.actions);
        }
    }

    // --- Module C (InvenEvaluator): Passive drop guard + Active pack equilibrium (prune & pickup) ---

    static final float BLOCK_ESSENTIAL_DROP_SCORE = 1.0f;
    static final int INVEN_PRUNE_COOLDOWN = 8;
    static final int INVEN_PRUNE_RETRY_AFTER = 25;
    static final int INVEN_PICKUP_COOLDOWN = 4;
    static final int INVEN_PICKUP_RETRY_AFTER = 20;
    static final int MAX_PRUNES_PER_TURN = 3;
    static final int RECENTLY_DROPPED_TTL = 150;
    static final float PACK_FULL_SWAP_MARGIN = 2.0f;

    @FunctionalInterface
    interface PackKeepEvaluator {
        float[] scoreKeep(PackState state);
    }

    @FunctionalInterface
    interface MarginalAddEvaluator {
        float[] scoreAdd(PackState state, List<InvenItem> candidates);
    }

    /**
     * Per-game state gate for {@link #autoPrunePack}: skips re-evaluating {@link InvenEvaluator}
     * when inventory, equipment, spells, status, and character context are unchanged.
     */
    static final class AutoInvenState {
        private Snapshot lastSnap;
        private CharContext lastCtx;
        private int lastStatusMask;
        private boolean valid;

        void invalidate() {
            valid = false;
            lastSnap = null;
            lastCtx = null;
        }

        boolean canSkip(Snapshot sc, CharContext ctx, int statusMask) {
            if (!valid) return false;
            if (statusMask != lastStatusMask) return false;
            if (!sc.samePanelChars(Snapshot.INVEN, lastSnap)) return false;
            if (!sc.samePanelChars(Snapshot.EQUIP, lastSnap)) return false;
            if (!sc.samePanelChars(Snapshot.SPELLS, lastSnap)) return false;
            return ctx.equals(lastCtx);
        }

        void recordNoPrune(Snapshot sc, CharContext ctx, int statusMask) {
            this.lastSnap = sc;
            this.lastCtx = ctx;
            this.lastStatusMask = statusMask;
            this.valid = true;
        }
    }

    /** Tracks recently dropped items on a tile so {@link #autoPickup} never re-picks them. */
    record DroppedEntry(int depth, int x, int y, int itemId, String normDesc, int action) {}

    /** Chosen pack-pruning action (consume 1 unit or drop 1 unit / whole stack). */
    record PruneCandidate(char letter, int slotIdx, String rawDesc, int itemId,
            boolean consume, char consumeCmd, boolean dropAll, float score) {}

    /** One floor item parsed from Row 0 ("You see ...") or a multi-item floor overlay. */
    record FloorItem(char letter, String desc, boolean noRoom, boolean fromOverlay) {}

    /** Chosen floor pickup (with optional whole-stack pack drop when pack is full). */
    record PickupCandidate(FloorItem floorItem, float score, PruneCandidate swapDrop) {}

    /**
     * Passive action guardrail using {@link InvenEvaluator} (mirrors {@link #adjustGearAction}):
     * blocks accidental drops ({@code d}) of essential non-wearable consumables/books/devices
     * ({@code keepScore > +1.0f} or essential survival floor) and repicks the lowest-utility copy
     * when multiple slots share the same item kind.
     */
    private GearAdjust adjustInvenAction(Snapshot sc, int[] symbolic, int[] resolvedKeys, Game g) {
        return adjustInvenActionCore(sc, symbolic, resolvedKeys, g.charContext(sc),
                !(g.consecutiveInvenBlocks >= MAX_CONSECUTIVE_GEAR_BLOCKS
                        && sc.stat(Snapshot.TURN) == g.invenBlockTurn),
                inven::scorePackKeep);
    }

    static GearAdjust adjustInvenActionCore(Snapshot sc, int[] symbolic, int[] resolvedKeys,
            CharContext ctx, boolean allowBlock, PackKeepEvaluator keepEval) {
        if (symbolic.length != resolvedKeys.length) return null;
        if (ItemActions.inStore(sc)) return null;
        List<ItemActions.Selection> sels = ItemActions.selections(symbolic, false);
        if (sels.isEmpty()) return null;

        ItemCatalog ic = ItemCatalog.get();
        GearCatalog gc = GearCatalog.get();
        InvenCatalog invCat = InvenCatalog.get();
        ItemActions.Pack pack = ItemActions.Pack.of(sc);

        for (ItemActions.Selection x : sels) {
            int cmd = symbolic[x.command()];
            if (cmd != 'd' || x.source() != ItemActions.Source.INVENTORY) continue;
            int targetLetter = resolvedKeys[x.pos()];
            int id = ItemActions.isItem(symbolic[x.pos()])
                    ? ItemActions.itemId(symbolic[x.pos()])
                    : pack.at(ItemActions.Source.INVENTORY, targetLetter);
            if (id < 0) continue;
            // Pure wearables (except fuel torches) are handled by adjustGearAction
            if (ic.isWearable(id) && id != invCat.idTorch) continue;

            List<PackSlot> slots = invCat.parsePackSlots(sc);
            if (slots.isEmpty()) continue;
            int slotIdx = -1;
            for (int i = 0; i < slots.size(); i++) {
                if (slots.get(i).letter() == targetLetter) {
                    slotIdx = i;
                    break;
                }
            }
            if (slotIdx < 0) continue;
            InvenItem target = slots.get(slotIdx).item();
            if (!target.isManagedCandidate()) continue;

            GearItem[] eq = gc.parseEquipment(sc);
            PackState ps = PackState.fromSnapshot(sc, ctx, eq);
            float[] keepScores = keepEval.scoreKeep(ps);
            if (slotIdx >= keepScores.length) continue;

            // If multiple pack slots share this itemId, pick the lowest keep-score copy
            int bestDropIdx = slotIdx;
            float bestDropScore = keepScores[slotIdx];
            for (int i = 0; i < slots.size() && i < keepScores.length; i++) {
                if (slots.get(i).item().itemId == target.itemId && keepScores[i] < bestDropScore) {
                    bestDropScore = keepScores[i];
                    bestDropIdx = i;
                }
            }

            InvenItem dropItem = slots.get(bestDropIdx).item();
            if (allowBlock && (bestDropScore > BLOCK_ESSENTIAL_DROP_SCORE
                    || isProtectedDungeonItem(dropItem, ps))) {
                return new GearAdjust(new int[] {Keys.ESCAPE}, true, false, 'd',
                        String.format("inven-scorer blocked d (%c) %s (keep %+.2f)",
                                slots.get(bestDropIdx).letter(), dropItem.raw, bestDropScore));
            }

            char repickLetter = slots.get(bestDropIdx).letter();
            if (repickLetter != targetLetter) {
                int[] out = resolvedKeys.clone();
                out[x.pos()] = repickLetter;
                return new GearAdjust(out, false, true, 0,
                        String.format("inven-scorer d picked lowest (%c) %s (keep %+.2f)",
                                repickLetter, dropItem.raw, bestDropScore));
            }
        }
        return null;
    }

    /** Protects core survival items from accidental dungeon drop or active pruning. */
    static boolean isProtectedDungeonItem(InvenItem it, PackState ps) {
        if (it == null || !it.present || it.itemId < 0 || it.def.isHarmful()) return false;
        InvenCatalog ic = InvenCatalog.get();
        ItemCatalog itemCat = ItemCatalog.get();
        int id = it.itemId;
        // Last copy of own class spellbook
        if (itemCat.isClassBook(ps.ctx.cls(), id)) {
            int copies = 0;
            for (InvenItem p : ps.packItems) if (p.itemId == id) copies += p.stackCount;
            if (copies <= 1) return true;
        }
        // Last 2 food rations when no Remove Hunger spell
        if (!InvenProps.hasSpellCap(ps.spellCapMask, InvenProps.SP_REMOVE_HUNGER)
                && it.def.hasCap(InvenProps.CAP_FOOD_HI)) {
            int food = 0;
            for (InvenItem p : ps.packItems) {
                if (p.present && !p.def.isHarmful()
                        && (p.def.hasCap(InvenProps.CAP_FOOD_HI) || p.def.hasCap(InvenProps.CAP_FOOD_LO))) {
                    food += p.stackCount;
                }
            }
            if (food <= 2) return true;
        }
        // Round-trip Word of Recall pair (<= 2) at maxDepth >= 2
        if (ps.ctx.maxDepth() >= TownMemory.MIN_RECALL_DEPTH
                && !InvenProps.hasSpellCap(ps.spellCapMask, InvenProps.SP_RECALL)
                && it.def.hasCap(InvenProps.CAP_RECALL)) {
            int rec = 0;
            for (InvenItem p : ps.packItems) {
                if (p.present && p.def.hasCap(InvenProps.CAP_RECALL)) {
                    rec += p.itemId == ic.idRodRecall ? p.stackCount * 10 : p.stackCount;
                }
            }
            if (rec <= 2) return true;
        }
        // Last 2 Phase Door / Teleport when no escape spell
        boolean hasEscSpell = InvenProps.hasSpellCap(ps.spellCapMask, InvenProps.SP_PHASE_DOOR)
                || InvenProps.hasSpellCap(ps.spellCapMask, InvenProps.SP_TELEPORT);
        if (!hasEscSpell && (it.def.hasCap(InvenProps.CAP_PHASE_DOOR) || it.def.hasCap(InvenProps.CAP_TELEPORT))) {
            int esc = 0;
            for (InvenItem p : ps.packItems) {
                if (p.present && (p.def.hasCap(InvenProps.CAP_PHASE_DOOR) || p.def.hasCap(InvenProps.CAP_TELEPORT))) {
                    esc += p.stackCount;
                }
            }
            if (esc <= 2) return true;
        }
        return false;
    }

    /**
     * Evaluates the pack for an active equilibrium prune (consume or drop), returning {@code null}
     * when the pack is clean, unsafe, or unchanged in {@code cache}.
     */
    static PruneCandidate selectAutoPruneCandidate(
            Snapshot sc,
            CharContext ctx,
            int actions,
            int nextPruneAt,
            int prunesThisTurn,
            AutoInvenState cache,
            PackKeepEvaluator keepEval,
            MarginalAddEvaluator addEval,
            UpgradeBatchEvaluator gearEval) {
        if (actions < nextPruneAt || prunesThisTurn >= MAX_PRUNES_PER_TURN) return null;
        if (!waitsForCommand(sc) || ItemActions.inStore(sc) || isHome(sc)) return null;
        if (sc.stat(Snapshot.CHP) * 2 < sc.stat(Snapshot.MHP)) return null;
        if (hasVisibleMonsters(sc)) return null;

        int statusMask = InvenCatalog.parseStatusMask(sc);
        if (cache != null && cache.canSkip(sc, ctx, statusMask)) return null;

        InvenCatalog ic = InvenCatalog.get();
        GearCatalog gc = GearCatalog.get();
        List<PackSlot> slots = ic.parsePackSlots(sc);
        int usedSlots = slots.size();
        int strInd = CombatCalc.statIndex(CombatCalc.baseStat(ctx, CombatCalc.STAT_STR));
        int speedPen = CombatCalc.burdenSpeedPenalty(Math.max(0, Math.round(ctx.burdenLb() * 10f)), strInd);

        if (usedSlots < 12 && speedPen <= 0) {
            if (cache != null) cache.recordNoPrune(sc, ctx, statusMask);
            return null;
        }

        GearItem[] eq = gc.parseEquipment(sc);
        PackState ps = PackState.fromSnapshot(sc, ctx, eq);
        float[] keepScores = keepEval.scoreKeep(ps);

        int bestIdx = -1;
        float bestScore = Float.POSITIVE_INFINITY;
        for (int i = 0; i < slots.size() && i < keepScores.length; i++) {
            InvenItem it = slots.get(i).item();
            if (!it.isManagedCandidate()) continue;
            if (isProtectedDungeonItem(it, ps)) continue;
            float score = keepScores[i];
            float thresh;
            if (it.def.isHarmful()) {
                thresh = -1.5f;
            } else if (usedSlots >= 23) {
                thresh = -0.75f;
            } else if (usedSlots >= 21) {
                thresh = -1.5f;
            } else if (usedSlots >= 20) {
                thresh = -2.5f;
            } else if (speedPen > 0 && it.stackCount * it.unitWeightLb >= 1.0f) {
                thresh = -2.0f;
            } else {
                continue;
            }
            if (score < thresh && score < bestScore) {
                bestScore = score;
                bestIdx = i;
            }
        }

        if (bestIdx >= 0) {
            if (cache != null) cache.invalidate();
            PackSlot psSlot = slots.get(bestIdx);
            InvenItem it = psSlot.item();
            // Borg-style consume-or-drop (borg_consume) for safe beneficial obsolete items
            char consumeCmd = safeConsumeCommand(sc, it, usedSlots, bestScore, statusMask);
            if (consumeCmd != 0) {
                return new PruneCandidate(psSlot.letter(), bestIdx, it.raw, it.itemId,
                        true, consumeCmd, false, bestScore);
            }
            boolean dropAll = shouldDropWholeStack(ps, bestIdx, it, bestScore, addEval);
            return new PruneCandidate(psSlot.letter(), bestIdx, it.raw, it.itemId,
                    false, (char) 0, dropAll, bestScore);
        }

        // Near-full dungeon pack fallback: drop clearly inferior known mundane wearables
        if (usedSlots >= 22 && sc.stat(Snapshot.DEPTH) > 0 && gearEval != null) {
            List<GearItem> wearCands = new ArrayList<>();
            List<PackSlot> wearSlots = new ArrayList<>();
            List<Integer> wearIndices = new ArrayList<>();
            for (int i = 0; i < slots.size(); i++) {
                PackSlot sl = slots.get(i);
                GearItem gi = gc.parse(sl.item().raw);
                if (gi == null || !gi.present || gi.unknown || gi.cursed || gi.isDigger()) continue;
                if (gi.artId > 0) continue;
                if (gi.egoId > 0 && usedSlots < 23) continue;
                wearCands.add(gi);
                wearSlots.add(sl);
                wearIndices.add(i);
            }
            if (!wearCands.isEmpty()) {
                GearEvaluator.UpgradeResult[] gRes = gearEval.evaluate(ctx, eq, wearCands, true);
                int worstW = -1;
                float worstDelta = Float.POSITIVE_INFINITY;
                for (int i = 0; i < wearCands.size(); i++) {
                    if (gRes[i] == null) continue;
                    float minDropDelta = wearCands.get(i).egoId > 0 ? -5.0f : -3.0f;
                    if (gRes[i].delta() < minDropDelta && gRes[i].delta() < worstDelta) {
                        worstDelta = gRes[i].delta();
                        worstW = i;
                    }
                }
                if (worstW >= 0) {
                    if (cache != null) cache.invalidate();
                    PackSlot sl = wearSlots.get(worstW);
                    return new PruneCandidate(sl.letter(), wearIndices.get(worstW), sl.item().raw,
                            sl.item().itemId, false, (char) 0, true, worstDelta);
                }
            }
        }

        if (cache != null) cache.recordNoPrune(sc, ctx, statusMask);
        return null;
    }

    /** Returns {@code 'q'} or {@code 'E'} if an obsolete item can be safely consumed instead of dropped. */
    private static char safeConsumeCommand(Snapshot sc, InvenItem it, int usedSlots, float keepScore, int statusMask) {
        if (it.unknown || it.cursed || it.def.isHarmful()) return 0;
        InvenCatalog ic = InvenCatalog.get();
        if (it.def.category() == InvenProps.CAT_POTION) {
            if (it.itemId == ic.idClw || it.itemId == ic.idCsw) {
                boolean needsMinorHeal = sc.stat(Snapshot.CHP) < sc.stat(Snapshot.MHP)
                        || (statusMask & (InvenProps.ST_CUT | InvenProps.ST_BLIND | InvenProps.ST_CONFUSED)) != 0;
                if (needsMinorHeal) return 'q';
            }
            if (usedSlots >= 21 && keepScore < -1.5f
                    && (it.def.hasCap(InvenProps.CAP_HERO_BERSERK) || it.def.hasCap(InvenProps.CAP_CURE_FEAR))) {
                return 'q';
            }
        } else if (it.def.category() == InvenProps.CAT_FOOD) {
            if (it.itemId != ic.idWaybread && !it.def.hasCap(InvenProps.CAP_STAT_GAIN)) {
                int foodStat = sc.stat(Snapshot.FOOD);
                boolean isFull = sc.row(Snapshot.ROWS - 1).contains("Full");
                if (!isFull && foodStat > 0 && foodStat < 7500) {
                    return 'E';
                }
            }
        }
        return 0;
    }

    /** True if dropping this item should drop the entire stack ({@code * <Enter>}) instead of 1 unit. */
    private static boolean shouldDropWholeStack(PackState ps, int slotIdx, InvenItem it, float keepScore,
            MarginalAddEvaluator addEval) {
        if (it.stackCount <= 1) return true;
        if (it.def.isHarmful() || it.cursed) return true;
        ItemCatalog itemCat = ItemCatalog.get();
        if (it.def.category() == InvenProps.CAT_BOOK && !itemCat.isClassBook(ps.ctx.cls(), it.itemId)) {
            return true;
        }
        if (it.def.ammoType() != 0 && it.def.ammoType() != ps.equip.bowAmmoBit()) {
            return true;
        }
        boolean isNecro = ps.ctx.cls() == CombatCalc.CLASS_NECROMANCER;
        boolean permLight = ps.equip.lightKind() == InvenProps.LIGHT_PERM || isNecro;
        if (permLight && (it.def.hasCap(InvenProps.CAP_FUEL_TORCH) || it.def.hasCap(InvenProps.CAP_FUEL_OIL))) {
            return true;
        }
        // Check whether even keeping 1 unit (with the entire stack removed) is still negative utility
        if (addEval != null && keepScore < -1.0f) {
            PackState withoutStack = ps.withoutPackUnits(slotIdx, it.stackCount);
            float[] singleScore = addEval.scoreAdd(withoutStack, List.of(it.singleUnit()));
            if (singleScore.length > 0 && singleScore[0] < -0.5f) {
                return true;
            }
        }
        return false;
    }

    /** Proactively consumes or drops strictly obsolete / harmful pack clutter when safe. */
    private void autoPrunePack(Slot s) throws IOException {
        Game g = s.game;
        Snapshot sc = s.screen;
        int turn = sc.stat(Snapshot.TURN);
        int prunesThisTurn = turn == g.invenPruneTurn ? g.invenPrunesThisTurn : 0;
        PruneCandidate cand = selectAutoPruneCandidate(
                sc, g.charContext(sc), g.actions, g.nextInvenPruneAt, prunesThisTurn,
                g.autoInvenState, inven::scorePackKeep, inven::scoreMarginalAdd,
                gear != null ? gear::evaluateUpgradesBatch : null);
        if (cand == null) return;

        int turnBefore = sc.stat(Snapshot.TURN);
        String invBefore = sc.panelText(Snapshot.INVEN);
        if (cand.consume()) {
            sc = s.env.step(cand.consumeCmd(), cand.letter());
            if (!waitsForCommand(sc) && !sc.isDead() && sc.row(0).matches(".*(which|Quantity|Really|ESC).*")) {
                sc = s.env.step(Keys.ESCAPE);
            }
        } else if (cand.dropAll()) {
            // Use 'k' + letter + 'a' (Ignore this item) so Angband's auto-pickup never re-grabs it;
            // fall back to regular drop if 'k' did not remove it from the pack.
            sc = executeIgnore(s, cand.letter(), invBefore);
        } else {
            sc = executeDrop(s, cand.letter(), false);
        }
        s.screen = sc;
        g.observe(sc);
        boolean changed = sc.stat(Snapshot.TURN) != turnBefore || !sc.panelText(Snapshot.INVEN).equals(invBefore);
        if (changed) {
            if (turnBefore != g.invenPruneTurn) {
                g.invenPruneTurn = turnBefore;
                g.invenPrunesThisTurn = 0;
            }
            g.invenPrunesThisTurn++;
            g.autoPruned++;
            if (cand.consume()) {
                g.autoConsumed++;
            } else {
                g.recordDroppedItem(sc, cand.itemId(), cand.rawDesc());
            }
            g.nextInvenPruneAt = g.actions + INVEN_PRUNE_COOLDOWN;
            g.note(String.format("auto-prune %s (%c) %s (score %+.2f%s): %s",
                    cand.consume() ? "consume '" + cand.consumeCmd() + "'" : "drop",
                    cand.letter(), cand.rawDesc(), cand.score(),
                    cand.dropAll() ? ", all" : ", 1", sc.row(0).strip()));
        } else {
            g.nextInvenPruneAt = g.actions + INVEN_PRUNE_RETRY_AFTER;
            g.note(String.format("auto-prune no-op (%c) %s: %s", cand.letter(), cand.rawDesc(), sc.row(0).strip()));
        }
    }

    /**
     * Ignores-and-drops a whole unwanted stack via {@code k <letter> a} ("This item only"),
     * so Angband's {@code do_autopickup} never immediately picks it back up on re-stepping.
     * Falls back to {@link #executeDrop} if the pack did not change.
     */
    private Snapshot executeIgnore(Slot s, char letter, String invBefore) throws IOException {
        Snapshot sc = s.env.step('k', letter);
        if (!sc.isDead() && sc.row(0).contains("Ignore:")) {
            sc = s.env.step('a');
        }
        for (int i = 0; i < 2 && !sc.isDead() && !waitsForCommand(sc)
                && sc.row(0).matches(".*(Ignore|Quantity|Really|Inven:|ESC).*"); i++) {
            sc = s.env.step(Keys.ESCAPE);
        }
        if (!sc.isDead() && sc.panelText(Snapshot.INVEN).equals(invBefore) && waitsForCommand(sc)) {
            return executeDrop(s, letter, true);
        }
        return sc;
    }

    /** Executes {@code d <letter>} (+ {@code * <Enter>} or {@code <Enter>} at Quantity prompt) and closes any prompt. */
    private Snapshot executeDrop(Slot s, char letter, boolean dropAll) throws IOException {
        Snapshot sc = s.env.step('d', letter);
        if (!sc.isDead() && sc.row(0).contains("Quantity")) {
            sc = dropAll ? s.env.step('*', Keys.ENTER) : s.env.step(Keys.ENTER);
        }
        for (int i = 0; i < 2 && !sc.isDead() && !waitsForCommand(sc)
                && sc.row(0).matches(".*(Drop which|Quantity|Really|Inven:|ESC).*"); i++) {
            sc = s.env.step(Keys.ESCAPE);
        }
        return sc;
    }

    private static final Pattern FLOOR_MENU_ROW = Pattern.compile("^\\s*([a-zA-Z])\\)\\s+(.+?)\\s*(?:\\d+\\.\\d\\s+lb)?\\s*$");
    private static final Pattern FLOOR_SINGLE_MSG = Pattern.compile("You (see|have no room for) ([^.]+)\\.");

    /** True if Row 0 shows Angband's multi-item floor overlay ("You see: " / "You have no room for the following objects: "). */
    public static boolean isFloorListOverlay(Snapshot sc) {
        String r0 = sc.row(0).strip();
        return r0.startsWith("You see:") || r0.startsWith("You have no room for the following objects");
    }

    /**
     * Parses floor items displayed by Angband 4.2 ({@code ui-display.c:see_floor_items}):
     * either a single-item Row-0 message ({@code "You see <item>."} / {@code "You have no room for <item>."})
     * or a multi-item floor overlay ({@code "You see:"} + {@code a) ...} rows).
     */
    static List<FloorItem> parseFloorItems(Snapshot sc) {
        String r0 = sc.row(0).strip();
        if (r0.isEmpty()) return List.of();
        GearCatalog gc = GearCatalog.get();
        InvenCatalog ic = InvenCatalog.get();

        if (isFloorListOverlay(sc)) {
            boolean noRoom = r0.startsWith("You have no room");
            List<FloorItem> out = new ArrayList<>();
            for (int y = 1; y < Snapshot.ROWS - 1; y++) {
                String row = sc.row(y);
                // Overlay may start at col 0 or col 13+
                String trimmed = row.length() > 13 && row.substring(0, 13).isBlank()
                        ? row.substring(13).strip()
                        : row.strip();
                Matcher m = FLOOR_MENU_ROW.matcher(trimmed);
                if (!m.matches()) continue;
                char letter = m.group(1).charAt(0);
                String desc = m.group(2).strip();
                if (isRecognizedFloorObject(desc, gc, ic)) {
                    out.add(new FloorItem(letter, desc, noRoom, true));
                }
            }
            return out;
        }

        Matcher m = FLOOR_SINGLE_MSG.matcher(r0);
        String verb = null;
        String desc = null;
        while (m.find()) {
            verb = m.group(1);
            desc = m.group(2).strip();
        }
        if (desc == null || desc.isEmpty()) return List.of();
        if (!isRecognizedFloorObject(desc, gc, ic)) return List.of();
        return List.of(new FloorItem((char) 0, desc, "have no room for".equals(verb), false));
    }

    private static boolean isRecognizedFloorObject(String desc, GearCatalog gc, InvenCatalog ic) {
        if (desc.isEmpty()) return false;
        String low = desc.toLowerCase(java.util.Locale.ROOT);
        if (low.startsWith("nothing") || low.startsWith("no store") || low.startsWith("no more ")
                || low.contains("worth of ") || low.equals("stars")) {
            return false;
        }
        GearItem gi = gc.parse(desc);
        if (gi != null && gi.present) return true;
        InvenItem it = ic.parse(desc);
        return it.present && it.isManagedCandidate();
    }

    static String normalizeItemDesc(String raw) {
        if (raw == null) return "";
        String s = raw.replaceAll("\\s+\\d+\\.\\d\\s+lb\\s*$", "").trim();
        s = s.replaceFirst("^\\d+\\s+", "");
        s = s.replaceFirst("^(?:a|an|the)\\s+", "");
        return s.toLowerCase(java.util.Locale.ROOT);
    }

    /**
     * Evaluates floor items under {@code @} using Module A ({@link GearEvaluator}) and Module C
     * ({@link InvenEvaluator}), returning the best positive-utility pickup (with an optional
     * whole-stack swap drop if the pack is full) or {@code null}.
     */
    static PickupCandidate selectAutoPickupCandidate(
            Snapshot sc,
            CharContext ctx,
            int actions,
            int nextPickupAt,
            float pickupMargin,
            float wieldMargin,
            List<DroppedEntry> recentlyDropped,
            PackKeepEvaluator keepEval,
            MarginalAddEvaluator addEval,
            UpgradeBatchEvaluator gearEval) {
        if (actions < nextPickupAt) return null;
        if (sc.stat(Snapshot.DEPTH) <= 0 || ItemActions.inStore(sc) || isHome(sc)) return null;
        boolean overlay = isFloorListOverlay(sc);
        if (!overlay && !waitsForCommand(sc)) return null;
        if (sc.stat(Snapshot.CHP) * 2 < sc.stat(Snapshot.MHP)) return null;
        if (hasVisibleMonsters(sc)) return null;

        List<FloorItem> floorItems = parseFloorItems(sc);
        if (floorItems.isEmpty()) return null;

        int depth = sc.stat(Snapshot.DEPTH);
        int[] pos = ObservationEncoder.findPlayer(sc);
        int px = pos != null ? pos[0] : -1;
        int py = pos != null ? pos[1] : -1;

        GearCatalog gc = GearCatalog.get();
        InvenCatalog ic = InvenCatalog.get();
        GearItem[] eq = gc.parseEquipment(sc);
        PackState ps = PackState.fromSnapshot(sc, ctx, eq);
        List<PackSlot> packSlots = ic.parsePackSlots(sc);
        int freeSlots = Math.max(0, InvenProps.MAX_PACK - packSlots.size());
        int strInd = CombatCalc.statIndex(CombatCalc.baseStat(ctx, CombatCalc.STAT_STR));
        int baseWgtTenths = Math.max(0, Math.round(ctx.burdenLb() * 10f));
        int baseSpeedPen = CombatCalc.burdenSpeedPenalty(baseWgtTenths, strInd);

        // Separate managed non-wearable floor items for 1 batched InvenEvaluator call
        List<InvenItem> managedCands = new ArrayList<>();
        int[] managedIdx = new int[floorItems.size()];
        int managedN = 0;
        GearItem[] floorGear = new GearItem[floorItems.size()];
        InvenItem[] floorInven = new InvenItem[floorItems.size()];
        boolean[] skipped = new boolean[floorItems.size()];

        for (int i = 0; i < floorItems.size(); i++) {
            FloorItem fi = floorItems.get(i);
            InvenItem it = ic.parse(fi.desc());
            GearItem gi = gc.parse(fi.desc());
            if (isRecentlyDroppedMatch(recentlyDropped, depth, px, py, it.itemId, fi.desc(), actions)) {
                skipped[i] = true;
                continue;
            }
            floorInven[i] = it;
            // Plain Wooden Torch is managed by InvenEvaluator; other wearables by GearEvaluator
            boolean pureWearable = gi != null && gi.present && (!it.isManagedCandidate() || gi.egoId > 0 || gi.artId > 0);
            if (pureWearable) {
                floorGear[i] = gi;
            } else if (it.isManagedCandidate()) {
                managedCands.add(it.singleUnit());
                managedIdx[managedN++] = i;
            } else {
                skipped[i] = true;
            }
        }

        float[] managedScores = managedN > 0 && addEval != null ? addEval.scoreAdd(ps, managedCands) : new float[0];
        float[] floorUtil = new float[floorItems.size()];
        Arrays.fill(floorUtil, Float.NEGATIVE_INFINITY);
        boolean[] hasRoom = new boolean[floorItems.size()];

        // Score managed non-wearable items
        for (int j = 0; j < managedN && j < managedScores.length; j++) {
            int i = managedIdx[j];
            InvenItem it = floorInven[i];
            if (it.def.isHarmful() || it.cursed) continue;
            float u = managedScores[j];
            if (it.unknown && freeSlots < 4) continue;
            if (u <= pickupMargin) continue;
            int addWgtTenths = Math.max(0, Math.round(it.stackCount * it.unitWeightLb * 10f));
            int newSpeedPen = CombatCalc.burdenSpeedPenalty(baseWgtTenths + addWgtTenths, strInd);
            if (newSpeedPen > baseSpeedPen && newSpeedPen > 0) continue;

            boolean isMatchAmmo = it.def.ammoType() != 0 && it.def.ammoType() == ps.equip.bowAmmoBit();
            boolean stacks = !isMatchAmmo && it.itemId >= 0 && it.def.category() != InvenProps.CAT_OTHER
                    && packContainsItemId(packSlots, it.itemId);
            hasRoom[i] = !floorItems.get(i).noRoom() && (freeSlots > 0 || stacks || isMatchAmmo);
            floorUtil[i] = u;
        }

        // Score wearable floor items in 1 batch if any
        List<GearItem> knownGearCands = new ArrayList<>();
        int[] knownGearIdx = new int[floorItems.size()];
        int knownGearN = 0;
        for (int i = 0; i < floorItems.size(); i++) {
            if (skipped[i] || floorGear[i] == null) continue;
            GearItem gi = floorGear[i];
            if (gi.cursed || gi.isDigger()) continue;
            if (gi.slot == GearProps.SLOT_LIGHT && !allowAutoWieldLight(ctx.cls(), eq[GearProps.EQ_LIGHT], gi)) {
                continue;
            }
            if (gi.unknown) {
                int minFree = (gi.slot == GearProps.SLOT_RING || gi.slot == GearProps.SLOT_AMULET
                        || gi.slot == GearProps.SLOT_LIGHT) ? 1 : 2;
                int probeSlot = probeTargetSlot(gi, eq);
                if (freeSlots >= minFree && probeSlot >= 0
                        && allowAutoWieldEquipment(ctx, eq, probeSlot, gi, 0f, wieldMargin)) {
                    int addWgtTenths = Math.max(0, Math.round(gi.weightLb * 10f));
                    int newSpeedPen = CombatCalc.burdenSpeedPenalty(baseWgtTenths + addWgtTenths, strInd);
                    if (newSpeedPen <= baseSpeedPen || newSpeedPen == 0) {
                        floorUtil[i] = 2.0f;
                        hasRoom[i] = !floorItems.get(i).noRoom() && freeSlots > 0;
                    }
                }
            } else if (gearEval != null) {
                knownGearCands.add(gi);
                knownGearIdx[knownGearN++] = i;
            }
        }
        if (knownGearN > 0) {
            GearEvaluator.UpgradeResult[] gRes = gearEval.evaluate(ctx, eq, knownGearCands, false);
            for (int j = 0; j < knownGearN; j++) {
                GearEvaluator.UpgradeResult up = gRes[j];
                if (up == null) continue;
                int i = knownGearIdx[j];
                GearItem gi = floorGear[i];
                float thresh = effectiveWieldMargin(ctx, eq, up.eqSlot(), gi, wieldMargin);
                if (up.delta() > thresh && allowAutoWieldEquipment(ctx, eq, up.eqSlot(), gi, up.delta(), wieldMargin)) {
                    floorUtil[i] = up.delta() + 1.5f;
                    hasRoom[i] = !floorItems.get(i).noRoom() && freeSlots > 0;
                }
            }
        }

        // Pick best floor item that either fits directly or cleanly beats worst droppable pack item
        int bestDirect = -1;
        float bestDirectUtil = Float.NEGATIVE_INFINITY;
        int bestSwap = -1;
        float bestSwapUtil = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < floorItems.size(); i++) {
            if (floorUtil[i] == Float.NEGATIVE_INFINITY) continue;
            if (hasRoom[i]) {
                if (floorUtil[i] > bestDirectUtil) {
                    bestDirectUtil = floorUtil[i];
                    bestDirect = i;
                }
            } else {
                if (floorUtil[i] > bestSwapUtil) {
                    bestSwapUtil = floorUtil[i];
                    bestSwap = i;
                }
            }
        }
        if (bestDirect >= 0) {
            return new PickupCandidate(floorItems.get(bestDirect), bestDirectUtil, null);
        }
        if (bestSwap >= 0 && keepEval != null) {
            float[] keepScores = keepEval.scoreKeep(ps);
            int worstIdx = -1;
            float worstKeep = Float.POSITIVE_INFINITY;
            for (int i = 0; i < packSlots.size() && i < keepScores.length; i++) {
                InvenItem pit = packSlots.get(i).item();
                if (!pit.isManagedCandidate()) continue;
                if (isProtectedDungeonItem(pit, ps)) continue;
                if (keepScores[i] >= 0.5f) continue;
                if (!shouldDropWholeStack(ps, i, pit, keepScores[i], addEval)) continue;
                if (keepScores[i] < worstKeep) {
                    worstKeep = keepScores[i];
                    worstIdx = i;
                }
            }
            if (worstIdx >= 0 && (bestSwapUtil - worstKeep) > PACK_FULL_SWAP_MARGIN) {
                PackSlot sl = packSlots.get(worstIdx);
                PruneCandidate drop = new PruneCandidate(sl.letter(), worstIdx, sl.item().raw,
                        sl.item().itemId, false, (char) 0, true, worstKeep);
                return new PickupCandidate(floorItems.get(bestSwap), bestSwapUtil, drop);
            }
        }
        return null;
    }

    private static boolean packContainsItemId(List<PackSlot> slots, int itemId) {
        for (PackSlot sl : slots) {
            if (sl.item().itemId == itemId) return true;
        }
        return false;
    }

    private static boolean isRecentlyDroppedMatch(List<DroppedEntry> list, int depth, int px, int py,
            int itemId, String desc, int actions) {
        if (list == null || list.isEmpty()) return false;
        String norm = normalizeItemDesc(desc);
        for (DroppedEntry e : list) {
            if (actions - e.action() > RECENTLY_DROPPED_TTL) continue;
            if (e.depth() != depth) continue;
            if (px >= 0 && e.x() >= 0 && (e.x() != px || e.y() != py)) continue;
            if ((itemId >= 0 && e.itemId() == itemId) || norm.equals(e.normDesc())) {
                return true;
            }
        }
        return false;
    }

    /** Proactively picks up a positive-utility floor item under {@code @} (with optional pack-full swap). */
    private void autoPickup(Slot s) throws IOException {
        Game g = s.game;
        Snapshot sc = s.screen;
        PickupCandidate cand = selectAutoPickupCandidate(
                sc, g.charContext(sc), g.actions, g.nextInvenPickupAt, pickupMargin, wieldMargin,
                g.recentlyDroppedItems, inven::scorePackKeep, inven::scoreMarginalAdd,
                gear != null ? gear::evaluateUpgradesBatch : null);
        if (cand == null) return;

        int turnBefore = sc.stat(Snapshot.TURN);
        String invBefore = sc.panelText(Snapshot.INVEN);
        String eqBefore = sc.panelText(Snapshot.EQUIP);

        // If standing on a multi-item floor overlay ("You see:"), first key dismisses overlay and runs
        if (cand.swapDrop() != null) {
            PruneCandidate drop = cand.swapDrop();
            sc = executeDrop(s, drop.letter(), true);
            s.screen = sc;
            g.observe(sc);
            g.recordDroppedItem(sc, drop.itemId(), drop.rawDesc());
            g.autoPruned++;
            g.note(String.format("auto-pickup swap-drop (%c) %s (keep %+.2f) for %s (util %+.2f)",
                    drop.letter(), drop.rawDesc(), drop.score(), cand.floorItem().desc(), cand.score()));
        }

        sc = s.env.step('g');
        if (!sc.isDead() && sc.row(0).contains("Get which item")) {
            char pickLetter = findFloorMenuLetter(sc, cand.floorItem());
            if (pickLetter != 0) {
                sc = s.env.step(pickLetter);
            }
            // Angband calls player_pickup_item recursively in menu mode; close any remaining menu
            for (int i = 0; i < 2 && !sc.isDead()
                    && (sc.row(0).contains("Get which item") || sc.row(0).contains("Quantity") || sc.row(0).contains("ESC")); i++) {
                sc = s.env.step(Keys.ESCAPE);
            }
        }
        if (!sc.isDead() && !waitsForCommand(sc)
                && (sc.row(0).contains("Get which") || sc.row(0).contains("Quantity") || sc.row(0).contains("ESC"))) {
            sc = s.env.step(Keys.ESCAPE);
        }
        s.screen = sc;
        g.observe(sc);

        boolean changed = sc.stat(Snapshot.TURN) != turnBefore
                || !sc.panelText(Snapshot.INVEN).equals(invBefore)
                || !sc.panelText(Snapshot.EQUIP).equals(eqBefore);
        if (changed) {
            g.autoPickedUp++;
            g.autoInvenState.invalidate();
            g.nextInvenPickupAt = g.actions + INVEN_PICKUP_COOLDOWN;
            g.note(String.format("auto-pickup %s (util %+.2f): %s",
                    cand.floorItem().desc(), cand.score(), sc.row(0).strip()));
        } else {
            g.nextInvenPickupAt = g.actions + INVEN_PICKUP_RETRY_AFTER;
            g.note(String.format("auto-pickup no-op %s: %s", cand.floorItem().desc(), sc.row(0).strip()));
        }
    }

    /**
     * True when the player in Town ({@code depth == 0}) has 0 food (and no {@code Remove Hunger}
     * spell) OR 0 light fuel turns (not Necromancer, no permanent/artifact light, and 0 matching
     * fuel in pack). Used by {@link Game#blockTownDive}.
     */
    public static boolean needsTownSuppliesBeforeDive(Snapshot s) {
        InvenCatalog ic = InvenCatalog.get();
        GearCatalog gc = GearCatalog.get();
        List<InvenItem> pack = ic.parsePack(s);
        long spellMask = InvenCatalog.parseSpellCapMask(s);
        boolean hasFood = InvenProps.hasSpellCap(spellMask, InvenProps.SP_REMOVE_HUNGER);
        int torches = 0, oil = 0;
        for (InvenItem it : pack) {
            if (!it.present || it.def.isHarmful()) continue;
            if (it.def.hasCap(InvenProps.CAP_FOOD_HI) || it.def.hasCap(InvenProps.CAP_FOOD_LO)) {
                hasFood = true;
            }
            if (it.itemId == ic.idTorch && !it.egoLight) torches += it.stackCount;
            if (it.itemId == ic.idFlaskOil) oil += it.stackCount;
        }
        if (!hasFood) return true;

        int cls = s.stat(Snapshot.CLASS);
        if (cls == CLASS_NECROMANCER) return false;
        GearItem[] eq = gc.parseEquipment(s);
        GearItem light = eq[GearProps.EQ_LIGHT];
        if (light != null && light.present) {
            boolean perm = (light.flags & NO_FUEL_MASK) != 0 || light.artId > 0;
            if (perm) return false;
            String low = light.raw != null ? light.raw.toLowerCase(java.util.Locale.ROOT) : "";
            int packFuelTurns = low.contains("lantern") ? oil * 7500 : torches * 5000;
            return (light.fuelTurns + packFuelTurns) <= 0;
        }
        // No light equipped at all: need at least 1 torch in pack
        return torches <= 0;
    }

    /** Finds the floor-menu letter matching {@code target} in a {@code "Get which item?"} menu. */
    static char findFloorMenuLetter(Snapshot sc, FloorItem target) {
        String targetNorm = normalizeItemDesc(target.desc());
        for (int y = 1; y < Snapshot.ROWS - 1; y++) {
            String row = sc.row(y);
            String trimmed = row.length() > 13 && row.substring(0, 13).isBlank()
                    ? row.substring(13).strip()
                    : row.strip();
            Matcher m = FLOOR_MENU_ROW.matcher(trimmed);
            if (!m.matches()) continue;
            char let = m.group(1).charAt(0);
            String desc = m.group(2).strip();
            if (normalizeItemDesc(desc).equals(targetNorm)) {
                return let;
            }
        }
        return target.fromOverlay() ? target.letter() : 0;
    }

    private static String invLine(Snapshot s, int letter) {
        for (int y = 1; y < Snapshot.ROWS; y++) {
            String r = s.panelRow(Snapshot.INVEN, y);
            if (r.charAt(0) == letter && r.charAt(1) == ')') return r.substring(3).strip();
        }
        return null;
    }

    /**
     * Learns a spell if the game shows that one can be learned and is waiting for a command:
     * 'G', the first offered book that is one of the class's books (priests learn a random spell
     * from it), then the first spell marked "unknown" (learnable) if the game asks which spell.
     * Anything still open afterwards is closed with Esc. If no spell was learned, the next
     * attempt waits {@link #STUDY_RETRY_AFTER} actions.
     */
    private void study(Slot s) throws IOException {
        Game g = s.game;
        Snapshot sc = s.screen;
        int before = studyCount(sc);
        if (before == 0 || g.actions < g.nextStudyAt || !waitsForCommand(sc)) return;
        if (sc.stat(Snapshot.CHP) * 2 < sc.stat(Snapshot.MHP)) return;
        StringBuilder keys = new StringBuilder("G");
        sc = s.env.step('G');
        if (sc.row(0).contains("which book")) {
            int book = menuLetter(sc, ownBookLetters(sc));
            if (book == 0) {
                keys.append("<Esc>");
                sc = s.env.step(Keys.ESCAPE);
            } else {
                keys.append((char) book);
                sc = s.env.step(book);
            }
        }
        // "Study which spell?", "... prayer?", "... ritual?": the realm's spell noun.
        if (sc.row(0).startsWith("Study which ") && !sc.row(0).contains("which book")) {
            int spell = menuLetter(sc, null);
            keys.append(spell == 0 ? "<Esc>" : String.valueOf((char) spell));
            sc = s.env.step(spell == 0 ? Keys.ESCAPE : spell);
        }
        if (!waitsForCommand(sc) && !sc.isDead() && sc.row(0).matches(".*(which|Inven:|ESC).*")) {
            keys.append("<Esc>");
            sc = s.env.step(Keys.ESCAPE);
        }
        s.screen = sc;
        g.observe(sc);
        if (studyCount(sc) < before) {
            g.studied++;
            g.note("auto-study " + keys + ": " + sc.row(0).strip());
        } else {
            g.studyFailed++;
            g.nextStudyAt = g.actions + STUDY_RETRY_AFTER;
            g.note("auto-study " + keys + " learned nothing: " + sc.row(0).strip());
        }
    }

    /** Spells the status bar says can be learned now from a carried book (white "Study (n)"), else 0. */
    static int studyCount(Snapshot s) {
        String bar = s.row(Snapshot.ROWS - 1);
        Matcher m = STUDY.matcher(bar);
        if (!m.find() || s.attrAt(m.start(), Snapshot.ROWS - 1) != COLOUR_WHITE) return 0;
        return Integer.parseInt(m.group(1));
    }

    private static final int COLOUR_WHITE = 1;

    private static int equipSlotForLetter(int key) {
        for (int i = 0; i < GearProps.EQUIP_LETTERS.length; i++) {
            if (GearProps.EQUIP_LETTERS[i] == key) return i;
        }
        return -1;
    }

    /** True when the game waits at the main command prompt (including when a target is sighted). */
    static boolean waitsForCommand(Snapshot s) {
        return ItemActions.waitsForCommand(s);
    }

    /** Inventory letters of the class's own spell books, indexed by keycode. */
    private static boolean[] ownBookLetters(Snapshot s) {
        boolean[] own = new boolean[128];
        ItemActions.Pack pack = ItemActions.Pack.of(s);
        ItemCatalog cat = ItemCatalog.get();
        for (int c = 'a'; c <= 'z'; c++) {
            int id = pack.at(ItemActions.Source.INVENTORY, c);
            own[c] = id != ItemCatalog.NONE && cat.isClassBook(s.stat(Snapshot.CLASS), id);
        }
        return own;
    }

    /**
     * Letter of the first menu row right of the sidebar: the first whose letter is set in
     * {@code allowed}, or (allowed == null) the first spell marked "unknown". 0 if none.
     */
    private static int menuLetter(Snapshot s, boolean[] allowed) {
        for (int y = 1; y < Snapshot.ROWS - 1; y++) {
            String row = s.row(y);
            Matcher m = MENU_LETTER.matcher(row);
            while (m.find()) {
                if (m.start() < 13) continue;
                int c = m.group(1).charAt(0);
                if (allowed != null ? c < 128 && allowed[c] : row.substring(m.end()).contains(" unknown")) return c;
                break;
            }
        }
        return 0;
    }

    private static boolean asksDirection(Snapshot s) {
        return s.row(0).toLowerCase().contains("direction");
    }

    private static final Pattern KILLED_BY = Pattern.compile("\\|\\s*by (.+?)\\.\\s*\\|");

    /** Steps through the death messages to the tombstone and reads "by <cause>." from it. */
    private static String deathCause(Slot s) {
        try {
            for (int i = 0; i < 5; i++) {
                Snapshot t = s.screen;
                for (int y = 0; y + 1 < Snapshot.ROWS; y++) {
                    if (t.row(y).contains("Killed on Level")) {
                        Matcher m = KILLED_BY.matcher(t.row(y + 1));
                        if (m.find()) return m.group(1).trim();
                    }
                }
                s.screen = s.env.step(' ');
            }
        } catch (IOException e) {
            // fall through
        }
        return s.game.lastMessage;
    }

    static final int RECENT_EVENTS_MAX = 60;
    static final int SUPPLY_LOG_MAX = 40;

    static boolean isStarvationCause(String cause) {
        return cause != null && cause.trim().equalsIgnoreCase("starvation");
    }

    static boolean isPoisonCause(String cause) {
        return cause != null && cause.toLowerCase(Locale.ROOT).contains("poison");
    }

    static boolean isStarvationOrPoisonCause(String cause) {
        return isStarvationCause(cause) || isPoisonCause(cause);
    }

    /** Summary of food / poison-cure / healing availability right before death. */
    record DeathInventoryDiag(
            int foodItems,
            int poisonCureItems,
            int healItems,
            boolean hasFoodSpell,
            boolean canCastFoodSpellNow,
            boolean hasPoisonCureSpell,
            boolean canCastPoisonCureSpellNow) {

        boolean hasFoodOption() {
            return foodItems > 0 || canCastFoodSpellNow;
        }

        boolean hasPoisonCureOption() {
            return poisonCureItems > 0 || canCastPoisonCureSpellNow;
        }

        String diagnosisTag(String cause) {
            if (isStarvationCause(cause)) {
                if (foodItems > 0 && canCastFoodSpellNow) return "HAD_FOOD_AND_SPELL";
                if (foodItems > 0) return "HAD_FOOD";
                if (canCastFoodSpellNow) return "HAD_FOOD_SPELL";
                if (hasFoodSpell) return "NO_FOOD_SPELL_OOM";
                return "NO_FOOD";
            }
            if (isPoisonCause(cause)) {
                if (poisonCureItems > 0 && canCastPoisonCureSpellNow) return "HAD_CURE_AND_SPELL";
                if (poisonCureItems > 0) return "HAD_POISON_CURE";
                if (canCastPoisonCureSpellNow) return "HAD_CURE_SPELL";
                if (hasPoisonCureSpell) return "NO_CURE_SPELL_OOM";
                return "NO_POISON_CURE";
            }
            return "";
        }

        String describe(String cause) {
            String tag = diagnosisTag(cause);
            String foodSp = canCastFoodSpellNow ? "castable" : (hasFoodSpell ? "known(oom)" : "no");
            String poisSp = canCastPoisonCureSpellNow ? "castable" : (hasPoisonCureSpell ? "known(oom)" : "no");
            return String.format("%sfood_items=%d, food_spell=%s, poison_cures=%d, poison_spell=%s, heal_items=%d",
                    tag.isEmpty() ? "" : tag + " | ", foodItems, foodSp, poisonCureItems, poisSp, healItems);
        }
    }

    static DeathInventoryDiag analyzeDeathInventory(Snapshot snap) {
        if (snap == null) return new DeathInventoryDiag(0, 0, 0, false, false, false, false);
        InvenCatalog ic = InvenCatalog.get();
        int foodItems = 0, poisonCureItems = 0, healItems = 0;
        for (InvenItem it : ic.parsePack(snap)) {
            if (!it.present || it.def.isHarmful()) continue;
            if (it.def.hasCap(InvenProps.CAP_FOOD_HI) || it.def.hasCap(InvenProps.CAP_FOOD_LO)) {
                foodItems += it.stackCount;
            }
            if (it.def.hasCap(InvenProps.CAP_CURE_POISON)) {
                poisonCureItems += it.stackCount;
            }
            if (it.def.hasCap(InvenProps.CAP_HEAL)) {
                healItems += it.stackCount;
            }
        }
        List<SpellPanel.Spell> spells = SpellPanel.parse(snap);
        long knownMask = spells.isEmpty() ? 0L
                : InvenCatalog.computeSpellCapMask(spells, Math.max(1, snap.stat(Snapshot.MSP)), -1);
        long nowMask = spells.isEmpty() ? 0L
                : InvenCatalog.computeSpellCapMask(spells, Math.max(0, snap.stat(Snapshot.CSP)), -1);
        return new DeathInventoryDiag(
                foodItems,
                poisonCureItems,
                healItems,
                InvenProps.hasSpellCap(knownMask, InvenProps.SP_REMOVE_HUNGER),
                InvenProps.hasSpellCap(nowMask, InvenProps.SP_REMOVE_HUNGER),
                InvenProps.hasSpellCap(knownMask, InvenProps.SP_CURE_POISON),
                InvenProps.hasSpellCap(nowMask, InvenProps.SP_CURE_POISON));
    }

    /** Formats equipment, inventory, and (if non-empty) spells once from the final alive snapshot. */
    static String formatFinalPanels(Snapshot snap) {
        if (snap == null) return "";
        StringBuilder sb = new StringBuilder(1024);
        sb.append(String.format("=== final state before end (d=%d clvl=%d hp=%d/%d sp=%d/%d au=%d food=%d turn=%d) ===%n",
                snap.stat(Snapshot.DEPTH), snap.stat(Snapshot.LEV),
                snap.stat(Snapshot.CHP), snap.stat(Snapshot.MHP),
                snap.stat(Snapshot.CSP), snap.stat(Snapshot.MSP),
                snap.stat(Snapshot.AU), snap.stat(Snapshot.FOOD),
                snap.stat(Snapshot.TURN)));
        String statusRow = snap.row(Snapshot.ROWS - 1).strip();
        if (!statusRow.isEmpty()) {
            sb.append("status: ").append(statusRow).append('\n');
        }
        String eq = snap.panelText(Snapshot.EQUIP);
        sb.append("--- equipment ---\n");
        sb.append(eq.isBlank() ? "(empty)\n" : eq);
        String inv = snap.panelText(Snapshot.INVEN);
        sb.append("--- inventory ---\n");
        sb.append(inv.isBlank() ? "(empty)\n" : inv);
        String sp = snap.panelText(Snapshot.SPELLS);
        if (!sp.isBlank()) {
            sb.append("--- spells ---\n").append(sp);
        }
        return sb.toString();
    }

    static String formatStarvationPoisonSummary(List<DeathInventoryDiag> starvDiags, List<DeathInventoryDiag> poisDiags) {
        if (starvDiags.isEmpty() && poisDiags.isEmpty()) return "";
        StringBuilder sb = new StringBuilder();
        sb.append("starvation/poison death breakdown:\n");
        if (!starvDiags.isEmpty()) {
            int hadAny = 0, hadPack = 0, hadSpellNow = 0, noFood = 0, spellOom = 0;
            for (DeathInventoryDiag d : starvDiags) {
                if (d == null) {
                    noFood++;
                    continue;
                }
                if (d.hasFoodOption()) {
                    hadAny++;
                    if (d.foodItems() > 0) hadPack++;
                    if (d.canCastFoodSpellNow()) hadSpellNow++;
                } else {
                    noFood++;
                    if (d.hasFoodSpell()) spellOom++;
                }
            }
            sb.append(String.format("  starvation: %d total -> had food/spell: %d (pack: %d, castable spell: %d), no food: %d%s%n",
                    starvDiags.size(), hadAny, hadPack, hadSpellNow, noFood,
                    spellOom > 0 ? String.format(" (spell oom: %d)", spellOom) : ""));
        }
        if (!poisDiags.isEmpty()) {
            int hadAny = 0, hadPack = 0, hadSpellNow = 0, noCure = 0, noCureHadHeal = 0, spellOom = 0;
            for (DeathInventoryDiag d : poisDiags) {
                if (d == null) {
                    noCure++;
                    continue;
                }
                if (d.hasPoisonCureOption()) {
                    hadAny++;
                    if (d.poisonCureItems() > 0) hadPack++;
                    if (d.canCastPoisonCureSpellNow()) hadSpellNow++;
                } else {
                    noCure++;
                    if (d.healItems() > 0) noCureHadHeal++;
                    if (d.hasPoisonCureSpell()) spellOom++;
                }
            }
            sb.append(String.format("  poison:     %d total -> had cure/spell: %d (pack: %d, castable spell: %d), no cure: %d (had heal: %d)%s%n",
                    poisDiags.size(), hadAny, hadPack, hadSpellNow, noCure, noCureHadHeal,
                    spellOom > 0 ? String.format(" (spell oom: %d)", spellOom) : ""));
        }
        return sb.toString();
    }

    /** Statistics (and optional logs) of one played game. */
    private final class Game {
        static final String CSV_HEADER = "game,race,class,outcome,actions,game_turns,max_depth,max_clvl,max_exp,gold,"
                + "frozen_actions,escapes,directions_sent,directions_dropped,truncated,item_actions,item_substitutions,"
                + "items_not_found,spell_substitutions,throw_list_switches,spells_studied,study_failed,"
                + "gear_blocked,gear_repicked,auto_wielded,store_visits,store_buys,store_sells,seconds,cause";
        final int id;
        final long gameSeed;
        final double temperature;
        final Random rng;
        final String race, cls;
        final long startNanos = System.nanoTime();
        final int startTurn;
        int actions, frozenTotal, frozen, unchanged, escapes, maxDepth, maxLevel, maxExp, gold, lastTurn;
        char[] lastChars;
        int directionsSent, directionsDropped, truncated, itemActions, substitutions, unresolved;
        int studied, studyFailed, nextStudyAt, spellSubstitutions, throwSwitches;
        int gearBlocked, gearRepicked, autoWielded, nextWieldAt;
        int gearBlockTurn = Integer.MIN_VALUE, consecutiveGearBlocks;
        boolean gearBlockTakeoff, gearBlockWield;
        int invenBlocked, autoPruned, autoConsumed, autoPickedUp;
        int nextInvenPruneAt, nextInvenPickupAt, invenPruneTurn = Integer.MIN_VALUE, invenPrunesThisTurn;
        int invenBlockTurn = Integer.MIN_VALUE, consecutiveInvenBlocks;
        boolean invenBlockDrop;
        final AutoInvenState autoInvenState = new AutoInvenState();
        final List<DroppedEntry> recentlyDroppedItems = new ArrayList<>();
        final TownMemory townMemory = new TownMemory();
        int townActions, generalStoreVisitsThisTown;
        int tunnelFailTurn = Integer.MIN_VALUE, consecutiveTunnelFails;
        boolean tunnelBlocked;
        final int[] lastAutoWieldAction = new int[GearProps.NUM_EQUIP];
        final String[] recentlyRemovedKey = new String[GearProps.NUM_EQUIP];
        final String[] probeReturnKey = new String[GearProps.NUM_EQUIP];
        final Set<String> probedUnknownGear = new HashSet<>();
        final AutoWieldState autoWieldState = new AutoWieldState();
        final ArrayDeque<String> autoWieldLog = new ArrayDeque<>();
        int storeVisits, storeBuys, storeSells;
        int navActions, tacticalActions, navInterrupts, navBlocked;
        final int[] navSkillCounts = new int[NavSkill.NUM_SKILLS];
        int cachedKitEqSig = 0, cachedKitClvl = -1;
        float cachedKitSurplus = Float.NaN;
        boolean droppedOnCurrentTile;
        final float[] lastSidebarStats = new float[5];
        boolean hasSidebarStats;
        int exitedStoreTurn = Integer.MIN_VALUE, exitedStoreGold = Integer.MIN_VALUE, exitedStoreInvenHash = 0;
        final Map<Integer, Integer> recentStoreDoors = new HashMap<>(); // (y*100+x) -> actions when exited
        int storeCooldownGold = Integer.MIN_VALUE, storeCooldownLevel = -1;
        String outcome, cause = "", lastMessage = "";
        long seconds;
        final PrintWriter keyLog;
        final ArrayDeque<String> screens;
        Snapshot lastAliveScreen;
        DeathInventoryDiag deathDiag;
        final ArrayDeque<String> recentEvents = new ArrayDeque<>();
        final ArrayDeque<String> supplyLog = new ArrayDeque<>();

        Game(int id, long gameSeed, double temperature, Snapshot first, boolean recorded) throws IOException {
            this.id = id;
            this.gameSeed = gameSeed;
            this.temperature = temperature;
            this.rng = new Random(gameSeed);
            Arrays.fill(lastAutoWieldAction, -1000);
            race = first.row(1).substring(0, 12).trim();
            cls = first.row(3).substring(0, 12).trim();
            startTurn = lastTurn = first.stat(Snapshot.TURN);
            lastChars = first.chars();
            if (!first.isDead()) lastAliveScreen = first;
            cacheSidebar(first);
            if (recorded) {
                keyLog = new PrintWriter(Files.newBufferedWriter(out.resolve(String.format("game-%03d-keys.txt", id))));
                keyLog.println("action\tturn\tdepth\tclvl\thp\tkeys\tmessage");
                screens = new ArrayDeque<>();
            } else {
                keyLog = null;
                screens = null;
            }
        }

        void recordAutoWield(int depth, String entry) {
            if (autoWieldLog.size() >= 80) autoWieldLog.removeFirst();
            autoWieldLog.addLast(String.format("  act=%d d=%d %s", actions, depth, entry));
        }

        void recordRecentEvent(String entry) {
            if (recentEvents.size() >= RECENT_EVENTS_MAX) recentEvents.removeFirst();
            recentEvents.addLast(entry);
        }

        void recordSupplyEvent(int depth, String entry) {
            if (supplyLog.size() >= SUPPLY_LOG_MAX) supplyLog.removeFirst();
            supplyLog.addLast(String.format("  act=%d d=%d %s", actions, depth, entry));
        }

        /**
         * Returns cached {@link GearEvaluator#evaluateKitSurplus} for the current equipment panel and
         * {@code clvl}, recomputing in a single batched pass only when equipment or {@code clvl} changes.
         */
        float cachedGearKitSurplus(Snapshot sc, CharContext cc) {
            if (gear == null || sc == null) return Float.NaN;
            int clvl = sc.stat(Snapshot.LEV);
            int eqSig = 1;
            for (int y = 0; y < GearProps.NUM_EQUIP; y++) {
                String r = sc.panelRow(Snapshot.EQUIP, y);
                if (!r.isBlank()) {
                    eqSig = 31 * eqSig + y;
                    eqSig = 31 * eqSig + r.hashCode();
                }
            }
            if (clvl == cachedKitClvl && eqSig == cachedKitEqSig && Float.isFinite(cachedKitSurplus)) {
                return cachedKitSurplus;
            }
            GearItem[] eq = GearCatalog.get().parseEquipment(sc);
            cachedKitSurplus = gear.evaluateKitSurplus(cc, eq);
            cachedKitEqSig = eqSig;
            cachedKitClvl = clvl;
            return cachedKitSurplus;
        }

        void before(Snapshot s, String keys) {
            if (!s.isDead()) lastAliveScreen = s;
            String msg = s.row(0).strip();
            if (!msg.isEmpty()) lastMessage = msg;
            StringBuilder ev = new StringBuilder(96);
            ev.append("  act=").append(actions)
                    .append(" t=").append(s.stat(Snapshot.TURN))
                    .append(" d=").append(s.stat(Snapshot.DEPTH))
                    .append(" hp=").append(s.stat(Snapshot.CHP)).append('/').append(s.stat(Snapshot.MHP))
                    .append(" food=").append(s.stat(Snapshot.FOOD))
                    .append(" keys=").append(keys);
            if (!msg.isEmpty()) ev.append(" | ").append(msg);
            recordRecentEvent(ev.toString());
            if (keyLog != null) {
                keyLog.printf("%d\t%d\t%d\t%d\t%d/%d\t%s\t%s%n", actions, s.stat(Snapshot.TURN), s.stat(Snapshot.DEPTH),
                        s.stat(Snapshot.LEV), s.stat(Snapshot.CHP), s.stat(Snapshot.MHP), keys, msg);
                screens.addLast(String.format("--- action %d  turn %d  keys %s%n%s", actions, s.stat(Snapshot.TURN), keys,
                        s.text()));
                if (screens.size() > recordScreens) screens.removeFirst();
            }
        }

        void note(String text) {
            if (keyLog != null) keyLog.println("#\t" + text);
            recordRecentEvent("  # " + text);
            if (text.startsWith("store-ctrl") || text.startsWith("auto-prune") || text.startsWith("auto-pickup")
                    || text.startsWith("item not found") || text.startsWith("substitute:")) {
                int depth = lastAliveScreen != null ? lastAliveScreen.stat(Snapshot.DEPTH) : maxDepth;
                recordSupplyEvent(depth, text);
            }
        }

        void after(Snapshot s) {
            actions++;
            if (!s.isDead()) lastAliveScreen = s;
            int turn = s.stat(Snapshot.TURN);
            if (turn == lastTurn) {
                frozen++;
                frozenTotal++;
            } else {
                frozen = 0;
                clearGearBlock();
                clearInvenBlock();
                clearTunnelBlock();
            }
            char[] chars = s.chars();
            unchanged = turn == lastTurn && Arrays.equals(chars, lastChars) ? unchanged + 1 : 0;
            lastChars = chars;
            lastTurn = turn;
            int depth = s.stat(Snapshot.DEPTH);
            if (depth == 0) {
                townActions++;
            } else {
                townActions = 0;
                generalStoreVisitsThisTown = 0;
                townMemory.onDepth(depth);
            }
            maxDepth = Math.max(maxDepth, depth);
            maxLevel = Math.max(maxLevel, s.stat(Snapshot.LEV));
            maxExp = Math.max(maxExp, s.stat(Snapshot.EXP));
            gold = s.stat(Snapshot.AU);
            cacheSidebar(s);
        }

        /** Takes in a screen reached without a model action (auto-study/auto-wield/store), so the next action compares with it. */
        void observe(Snapshot s) {
            if (!s.isDead()) lastAliveScreen = s;
            int turn = s.stat(Snapshot.TURN);
            if (turn != lastTurn) {
                clearGearBlock();
                clearInvenBlock();
                clearTunnelBlock();
            }
            lastTurn = turn;
            lastChars = s.chars();
            int depth = s.stat(Snapshot.DEPTH);
            if (depth > 0) {
                townActions = 0;
                generalStoreVisitsThisTown = 0;
                townMemory.onDepth(depth);
            }
            maxLevel = Math.max(maxLevel, s.stat(Snapshot.LEV));
            maxExp = Math.max(maxExp, s.stat(Snapshot.EXP));
            gold = s.stat(Snapshot.AU);
            cacheSidebar(s);
        }

        void recordGearBlock(int turn, int cmd) {
            if (turn != gearBlockTurn) {
                gearBlockTurn = turn;
                consecutiveGearBlocks = 0;
                gearBlockTakeoff = false;
                gearBlockWield = false;
            }
            consecutiveGearBlocks++;
            if (cmd == 't') gearBlockTakeoff = true;
            else if (cmd == 'w') gearBlockWield = true;
        }

        void clearGearBlock() {
            consecutiveGearBlocks = 0;
            gearBlockTakeoff = false;
            gearBlockWield = false;
        }

        void recordInvenBlock(int turn) {
            if (turn != invenBlockTurn) {
                invenBlockTurn = turn;
                consecutiveInvenBlocks = 0;
                invenBlockDrop = false;
            }
            consecutiveInvenBlocks++;
            invenBlockDrop = true;
        }

        void clearInvenBlock() {
            consecutiveInvenBlocks = 0;
            invenBlockDrop = false;
        }

        /** Masks {@code d} at command start for the rest of the turn after {@link #adjustInvenAction} blocked it. */
        boolean[] blockTurnlessInvenCmds(Snapshot s, int[] prefix, int len, boolean[] blocked) {
            if (!invenBlockDrop) return blocked;
            if (s.stat(Snapshot.TURN) != invenBlockTurn) {
                clearInvenBlock();
                return blocked;
            }
            if (ItemActions.inStore(s) || !waitsForCommand(s)) return blocked;
            int i = 0;
            while (i < len && (prefix[i] == Keys.ESCAPE || prefix[i] == Keys.ENTER)) i++;
            if (i != len) return blocked;
            if (blocked == null) blocked = new boolean[128];
            blocked['d'] = true;
            return blocked;
        }

        void recordDroppedItem(Snapshot s, int itemId, String rawDesc) {
            recentlyDroppedItems.removeIf(e -> actions - e.action() > RECENTLY_DROPPED_TTL);
            if (recentlyDroppedItems.size() >= 64) recentlyDroppedItems.remove(0);
            int[] pos = ObservationEncoder.findPlayer(s);
            int px = pos != null ? pos[0] : -1;
            int py = pos != null ? pos[1] : -1;
            recentlyDroppedItems.add(new DroppedEntry(
                    s.stat(Snapshot.DEPTH), px, py, itemId, normalizeItemDesc(rawDesc), actions));
            droppedOnCurrentTile = true;
        }

        int blockedTownStoresMask(Snapshot s, FloorMemory floor, boolean blockDive) {
            if (s.stat(Snapshot.DEPTH) != 0) {
                if (!recentStoreDoors.isEmpty()) recentStoreDoors.clear();
                return 0;
            }
            if (recentStoreDoors.isEmpty()) return 0;
            if (s.stat(Snapshot.AU) != storeCooldownGold || s.stat(Snapshot.LEV) != storeCooldownLevel) {
                recentStoreDoors.clear();
                return 0;
            }
            recentStoreDoors.values().removeIf(a -> actions - a >= 120);
            if (blockDive && generalStoreVisitsThisTown < 2 && !recentStoreDoors.isEmpty()) {
                recentStoreDoors.clear();
                return 0;
            }
            int mask = 0;
            for (int st = 0; st < StoreScreen.NUM_STORES; st++) {
                GridPos pos = floor.findTownStorePos(st);
                if (pos != null) {
                    int screenX = FloorMemory.COL_MAP + (pos.x() - floor.panelX());
                    int screenY = FloorMemory.ROW_MAP + (pos.y() - floor.panelY());
                    if (recentStoreDoors.containsKey(screenY * 100 + screenX)) {
                        mask |= (1 << st);
                    }
                }
            }
            return mask;
        }

        /**
         * Town Dive Guard: prevents descending {@code >} from Town ({@code depth 0}) with 0 food
         * or 0 light fuel turns when the player can afford supplies ({@code AU >= 6}) and has spent
         * fewer than 80 actions in town (strict cap prevents any stuck loop).
         */
        boolean[] blockTownDive(Snapshot s, boolean[] blocked) {
            if (s.stat(Snapshot.DEPTH) != 0 || townActions >= 80 || s.stat(Snapshot.AU) < 6) return blocked;
            if (ItemActions.inStore(s) || !waitsForCommand(s)) return blocked;
            if (!needsTownSuppliesBeforeDive(s)) return blocked;
            if (blocked == null) blocked = new boolean[128];
            blocked['>'] = true;
            if (generalStoreVisitsThisTown < 2 && !recentStoreDoors.isEmpty()) {
                recentStoreDoors.clear();
            }
            return blocked;
        }

        /**
         * Under-Leveled Descent Guard: prevents {@code TACTICAL} ({@code BcPolicyV2}) from
         * pressing {@code >} when below {@link DiveReadiness#minDescentLevel(int, int)} for
         * {@code depth + 1}, matching the {@link RuleNavPlanner} / {@link LearnedNavPlanner}
         * depth-vs-clvl curve.
         */
        boolean[] blockUnderLeveledDescent(Snapshot s, boolean[] blocked) {
            if (!shouldBlockUnderLeveledDescent(s, actions, frozen)) return blocked;
            if (blocked == null) blocked = new boolean[128];
            blocked['>'] = true;
            return blocked;
        }

        /**
         * Masks {@code t} and/or {@code w} at command start for the rest of the current game turn
         * after {@link #adjustGearAction} rejected that command, forcing the decoder to choose a
         * different action instead of looping on turnless {@code <Esc>}.
         */
        boolean[] blockTurnlessGearCmds(Snapshot s, int[] prefix, int len, boolean[] blocked) {
            if (!gearBlockTakeoff && !gearBlockWield) return blocked;
            if (s.stat(Snapshot.TURN) != gearBlockTurn) {
                clearGearBlock();
                return blocked;
            }
            if (ItemActions.inStore(s) || !waitsForCommand(s)) return blocked;
            int i = 0;
            while (i < len && (prefix[i] == Keys.ESCAPE || prefix[i] == Keys.ENTER)) i++;
            if (i != len) return blocked;
            if (blocked == null) blocked = new boolean[128];
            if (gearBlockTakeoff) blocked['t'] = true;
            if (gearBlockWield) blocked['w'] = true;
            return blocked;
        }

        void recordTurnlessTunnel(int turn, boolean permanentRock) {
            if (turn != tunnelFailTurn) {
                tunnelFailTurn = turn;
                consecutiveTunnelFails = 0;
                tunnelBlocked = false;
            }
            consecutiveTunnelFails++;
            if (permanentRock || consecutiveTunnelFails >= 2) {
                tunnelBlocked = true;
            }
        }

        void clearTunnelBlock() {
            consecutiveTunnelFails = 0;
            tunnelBlocked = false;
        }

        /**
         * Masks {@code T} at command start for the rest of the current game turn after tunneling
         * failed to advance game time (e.g. permanent rock or empty floor), preventing 300-action
         * frozen tunnel loops at low temperature.
         */
        boolean[] blockTurnlessTunnelCmds(Snapshot s, int[] prefix, int len, boolean[] blocked) {
            if (!tunnelBlocked) return blocked;
            if (s.stat(Snapshot.TURN) != tunnelFailTurn) {
                clearTunnelBlock();
                return blocked;
            }
            if (ItemActions.inStore(s) || !waitsForCommand(s)) return blocked;
            int i = 0;
            while (i < len && (prefix[i] == Keys.ESCAPE || prefix[i] == Keys.ENTER)) i++;
            if (i != len) return blocked;
            if (blocked == null) blocked = new boolean[128];
            blocked['T'] = true;
            return blocked;
        }

        void cacheSidebar(Snapshot s) {
            if (s.row(8).startsWith("STR:")) {
                CharContext c = GearCatalog.parseCharContext(s);
                lastSidebarStats[0] = c.str();
                lastSidebarStats[1] = c.intel();
                lastSidebarStats[2] = c.wis();
                lastSidebarStats[3] = c.dex();
                lastSidebarStats[4] = c.con();
                hasSidebarStats = true;
            }
        }

        CharContext charContext(Snapshot s) {
            CharContext c = GearCatalog.parseCharContext(s);
            if (c.hasSidebarStats() || !hasSidebarStats) return c;
            return new CharContext(c.race(), c.cls(), c.clvl(), c.depth(), c.maxDepth(),
                    c.mhp(), c.msp(), c.au(), c.caster(),
                    lastSidebarStats[0], lastSidebarStats[1], lastSidebarStats[2],
                    lastSidebarStats[3], lastSidebarStats[4], true, c.burdenLb(), c.ammoMask());
        }

        void markStoreExited(Snapshot s) {
            exitedStoreTurn = s.stat(Snapshot.TURN);
            exitedStoreGold = s.stat(Snapshot.AU);
            exitedStoreInvenHash = s.panelText(Snapshot.INVEN).hashCode();
            if (s.stat(Snapshot.DEPTH) == 0) {
                int[] at = ObservationEncoder.findPlayer(s);
                if (at != null) {
                    recentStoreDoors.put(at[1] * 100 + at[0], actions);
                    storeCooldownGold = s.stat(Snapshot.AU);
                    storeCooldownLevel = s.stat(Snapshot.LEV);
                }
            }
        }

        boolean justExitedStore(Snapshot s) {
            return exitedStoreTurn != Integer.MIN_VALUE
                    && s.stat(Snapshot.TURN) == exitedStoreTurn
                    && s.stat(Snapshot.AU) == exitedStoreGold
                    && s.panelText(Snapshot.INVEN).hashCode() == exitedStoreInvenHash;
        }

        /**
         * Blocks re-entering a shop door we recently left in town until gold/level/depth changes
         * or 120 actions elapse, preventing town store-bounce loops.
         */
        boolean[] blockStoreReentry(Snapshot s, boolean[] blocked) {
            if (s.stat(Snapshot.DEPTH) > 0) {
                if (!recentStoreDoors.isEmpty()) recentStoreDoors.clear();
                return blocked;
            }
            if (recentStoreDoors.isEmpty() && !justExitedStore(s)) return blocked;
            if (s.stat(Snapshot.AU) != storeCooldownGold || s.stat(Snapshot.LEV) != storeCooldownLevel) {
                recentStoreDoors.clear();
            }
            if (justExitedStore(s)) {
                if (blocked == null) blocked = new boolean[128];
                blocked['5'] = true;
                blocked[','] = true;
            }
            int[] at = ObservationEncoder.findPlayer(s);
            if (at == null || recentStoreDoors.isEmpty()) return blocked;
            int px = at[0], py = at[1];
            recentStoreDoors.values().removeIf(a -> actions - a >= 120);
            if (recentStoreDoors.containsKey(py * 100 + px)) {
                if (blocked == null) blocked = new boolean[128];
                blocked['5'] = true;
                blocked[','] = true;
            }
            // Block stepping directly back onto a recently exited shop door
            int[] dirs = {'1', '2', '3', '4', '6', '7', '8', '9'};
            int[] dxs = {-1, 0, 1, -1, 1, -1, 0, 1};
            int[] dys = {1, 1, 1, 0, 0, -1, -1, -1};
            for (int i = 0; i < dirs.length; i++) {
                if (recentStoreDoors.containsKey((py + dys[i]) * 100 + (px + dxs[i]))) {
                    if (blocked == null) blocked = new boolean[128];
                    blocked[dirs[i]] = true;
                }
            }
            return blocked;
        }

        void finish() throws IOException {
            seconds = (System.nanoTime() - startNanos) / 1_000_000_000L;
            autoWieldState.invalidate();
            autoInvenState.invalidate();
            if ("died".equals(outcome) && lastAliveScreen != null) {
                deathDiag = analyzeDeathInventory(lastAliveScreen);
            }
            if (keyLog != null) {
                keyLog.close();
                StringBuilder sb = new StringBuilder();
                for (String scr : screens) sb.append(scr);
                if (lastAliveScreen != null) {
                    sb.append(formatFinalPanels(lastAliveScreen));
                }
                Files.writeString(out.resolve(String.format("game-%03d-last-screens.txt", id)), sb.toString());
            }
            if ("died".equals(outcome) && isStarvationOrPoisonCause(cause)) {
                StringBuilder sb = new StringBuilder();
                int deathDepth = lastAliveScreen != null ? lastAliveScreen.stat(Snapshot.DEPTH) : maxDepth;
                sb.append(String.format("=== game %d (seed=%s) %s %s: died of %s after %,d actions (%,d turns), depth %d (max %d), clvl %d, au %d ===%n",
                        id, Long.toUnsignedString(gameSeed & 0xFFFFFFFFL), race, cls, cause, actions,
                        lastTurn - startTurn, deathDepth, maxDepth, maxLevel, gold));
                sb.append(String.format("stats: store_visits=%d buys=%d sells=%d, auto_pruned=%d (consumed=%d), inven_blocked=%d, auto_picked_up=%d, item_not_found=%d, substitutions=%d%n",
                        storeVisits, storeBuys, storeSells, autoPruned, autoConsumed, invenBlocked, autoPickedUp,
                        unresolved, substitutions));
                if (deathDiag != null) {
                    sb.append("diagnosis: ").append(deathDiag.describe(cause)).append('\n');
                }
                if (lastAliveScreen != null) {
                    sb.append(formatFinalPanels(lastAliveScreen));
                }
                if (!supplyLog.isEmpty()) {
                    sb.append("--- recent supply/store/prune/item events (").append(supplyLog.size()).append(") ---\n");
                    for (String line : supplyLog) sb.append(line).append('\n');
                }
                if (!recentEvents.isEmpty()) {
                    sb.append("--- recent actions before death (").append(recentEvents.size()).append(") ---\n");
                    for (String line : recentEvents) sb.append(line).append('\n');
                }
                sb.append('\n');
                Files.writeString(out.resolve("starvation-poison-deaths.txt"), sb.toString(),
                        StandardOpenOption.CREATE, StandardOpenOption.APPEND);
            }
            if (autoWielded > 30) {
                StringBuilder sb = new StringBuilder();
                sb.append(String.format("=== game %d (seed=%s) %s %s: auto_wielded=%d in %d actions, depth %d, clvl %d, %s ===%n",
                        id, Long.toUnsignedString(gameSeed & 0xFFFFFFFFL), race, cls, autoWielded, actions, maxDepth, maxLevel, outcome));
                for (String line : autoWieldLog) sb.append(line).append('\n');
                Files.writeString(out.resolve("auto-wield-anomalies.txt"), sb.toString(),
                        StandardOpenOption.CREATE, StandardOpenOption.APPEND);
            }
            // Free per-game buffers once written so long runs don't retain Snapshot/log memory.
            lastAliveScreen = null;
            if (screens != null) screens.clear();
            recentEvents.clear();
            supplyLog.clear();
            autoWieldLog.clear();
        }

        String csv() {
            return String.join(",", String.valueOf(id), quote(race), quote(cls), outcome, String.valueOf(actions),
                    String.valueOf(lastTurn - startTurn), String.valueOf(maxDepth), String.valueOf(maxLevel),
                    String.valueOf(maxExp), String.valueOf(gold), String.valueOf(frozenTotal), String.valueOf(escapes),
                    String.valueOf(directionsSent), String.valueOf(directionsDropped), String.valueOf(truncated),
                    String.valueOf(itemActions), String.valueOf(substitutions), String.valueOf(unresolved),
                    String.valueOf(spellSubstitutions), String.valueOf(throwSwitches), String.valueOf(studied), String.valueOf(studyFailed),
                    String.valueOf(gearBlocked), String.valueOf(gearRepicked), String.valueOf(autoWielded),
                    String.valueOf(storeVisits), String.valueOf(storeBuys), String.valueOf(storeSells),
                    String.valueOf(seconds), quote(cause));
        }

        String summaryLine() {
            return String.format("game %d: %s %s %s after %,d actions (%,d game turns), depth %d, clvl %d%s", id, race, cls,
                    outcome, actions, lastTurn - startTurn, maxDepth, maxLevel, cause.isEmpty() ? "" : ": " + cause);
        }
    }

    private String summary(long nanos) {
        StringBuilder sb = new StringBuilder();
        List<Game> g = finished;
        sb.append(String.format("%n%d games in %s, %,d actions%n", g.size(), elapsed(nanos),
                g.stream().mapToLong(x -> x.actions).sum()));
        Map<String, Integer> outcomes = new HashMap<>();
        for (Game x : g) outcomes.merge(x.outcome, 1, Integer::sum);
        sb.append("outcomes: ").append(outcomes).append('\n');
        sb.append(String.format("max depth: mean %.1f, median %d, best %d%n", mean(g, x -> x.maxDepth),
                median(g, x -> x.maxDepth), g.stream().mapToInt(x -> x.maxDepth).max().orElse(0)));
        sb.append(String.format("char level: mean %.1f, median %d, best %d%n", mean(g, x -> x.maxLevel),
                median(g, x -> x.maxLevel), g.stream().mapToInt(x -> x.maxLevel).max().orElse(0)));
        sb.append(String.format("actions per game: mean %,.0f, median %,d; game turns: median %,d%n",
                mean(g, x -> x.actions), median(g, x -> x.actions), median(g, x -> x.lastTurn - x.startTurn)));
        long acts = g.stream().mapToLong(x -> x.actions).sum();
        sb.append(String.format("actions without game time passing: %.1f%%; Esc presses by the player: %,d%n",
                100.0 * g.stream().mapToLong(x -> x.frozenTotal).sum() / Math.max(acts, 1),
                g.stream().mapToLong(x -> x.escapes).sum()));
        sb.append(String.format("queued directions sent %,d, dropped %,d; actions cut at %d keys: %,d%n",
                g.stream().mapToLong(x -> x.directionsSent).sum(), g.stream().mapToLong(x -> x.directionsDropped).sum(),
                ActionCodec.MAX_LEN, g.stream().mapToLong(x -> x.truncated).sum()));
        sb.append(String.format("actions with items %,d: substitutes used %,d (spells %,d), items not found or spells "
                + "not castable (sent Esc) %,d; throws switched from the throwing list to the inventory %,d%n",
                g.stream().mapToLong(x -> x.itemActions).sum(), g.stream().mapToLong(x -> x.substitutions).sum(),
                g.stream().mapToLong(x -> x.spellSubstitutions).sum(), g.stream().mapToLong(x -> x.unresolved).sum(),
                g.stream().mapToLong(x -> x.throwSwitches).sum()));
        if (autoStudy) {
            sb.append(String.format("auto-study: spells learned %,d, attempts that learned nothing %,d%n",
                    g.stream().mapToLong(x -> x.studied).sum(), g.stream().mapToLong(x -> x.studyFailed).sum()));
        }
        if (gear != null) {
            sb.append(String.format("gear-scorer: downgrades blocked %,d, copies repicked %,d, auto-wielded %,d%n",
                    g.stream().mapToLong(x -> x.gearBlocked).sum(), g.stream().mapToLong(x -> x.gearRepicked).sum(),
                    g.stream().mapToLong(x -> x.autoWielded).sum()));
        }
        if (inven != null) {
            sb.append(String.format("inven-scorer: drops blocked %,d, auto-pruned %,d (consumed %,d), auto-picked-up %,d%n",
                    g.stream().mapToLong(x -> x.invenBlocked).sum(), g.stream().mapToLong(x -> x.autoPruned).sum(),
                    g.stream().mapToLong(x -> x.autoConsumed).sum(), g.stream().mapToLong(x -> x.autoPickedUp).sum()));
        }
        if (storeCtrl != null) {
            sb.append(String.format("store-ctrl: visits %,d, buys %,d, sells %,d%n",
                    g.stream().mapToLong(x -> x.storeVisits).sum(), g.stream().mapToLong(x -> x.storeBuys).sum(),
                    g.stream().mapToLong(x -> x.storeSells).sum()));
        }
        if (navMode != NavMode.OFF) {
            long navTot = g.stream().mapToLong(x -> x.navActions).sum();
            long tacTot = g.stream().mapToLong(x -> x.tacticalActions).sum();
            long navDecTot = Math.max(1L, navTot + tacTot);
            long navInt = g.stream().mapToLong(x -> x.navInterrupts).sum();
            long navBlk = g.stream().mapToLong(x -> x.navBlocked).sum();
            sb.append(String.format("navigation (%s): nav %,d (%.1f%%), tactical %,d (%.1f%%), interrupts %,d, blocked %,d%n",
                    navMode.cliName(), navTot, 100.0 * navTot / navDecTot,
                    tacTot, 100.0 * tacTot / navDecTot, navInt, navBlk));
            long[] skillTotals = new long[NavSkill.NUM_SKILLS];
            for (Game x : g) {
                for (int k = 0; k < NavSkill.NUM_SKILLS; k++) {
                    skillTotals[k] += x.navSkillCounts[k];
                }
            }
            StringBuilder skLine = new StringBuilder("  nav skills:");
            boolean anySk = false;
            for (NavSkill sk : NavSkill.values()) {
                long cnt = skillTotals[sk.ordinal()];
                if (cnt > 0) {
                    skLine.append(String.format("%s %s %,d (%.1f%%)",
                            anySk ? "," : "", sk.name(), cnt, 100.0 * cnt / Math.max(1L, navTot)));
                    anySk = true;
                }
            }
            if (anySk) {
                sb.append(skLine).append('\n');
            }
        }
        Map<String, Integer> causes = new HashMap<>();
        List<DeathInventoryDiag> starvDiags = new ArrayList<>();
        List<DeathInventoryDiag> poisDiags = new ArrayList<>();
        for (Game x : g) {
            if ("died".equals(x.outcome)) {
                causes.merge(x.cause, 1, Integer::sum);
                if (isStarvationCause(x.cause)) starvDiags.add(x.deathDiag);
                else if (isPoisonCause(x.cause)) poisDiags.add(x.deathDiag);
            }
        }
        sb.append("causes of death:\n");
        causes.entrySet().stream().sorted((a, b) -> b.getValue() - a.getValue()).limit(15)
                .forEach(e -> sb.append(String.format("  %4d  %s%n", e.getValue(), e.getKey())));
        String spSummary = formatStarvationPoisonSummary(starvDiags, poisDiags);
        if (!spSummary.isEmpty()) sb.append(spSummary);
        long total = actionCounts.values().stream().mapToLong(Integer::longValue).sum();
        sb.append("most common actions:\n");
        actionCounts.entrySet().stream().sorted((a, b) -> b.getValue() - a.getValue()).limit(20)
                .forEach(e -> sb.append(String.format("  %6.2f%%  %s%n", 100.0 * e.getValue() / Math.max(total, 1), e.getKey())));
        return sb.toString();
    }

    private static double mean(List<Game> g, java.util.function.ToIntFunction<Game> f) {
        return g.stream().mapToInt(f).average().orElse(0);
    }

    private static int median(List<Game> g, java.util.function.ToIntFunction<Game> f) {
        int[] v = g.stream().mapToInt(f).sorted().toArray();
        return v.length == 0 ? 0 : v[v.length / 2];
    }

    private static String quote(String s) {
        return "\"" + (s == null ? "" : s.replace("\"", "\"\"")) + "\"";
    }

    private static boolean allTrue(boolean[] a) {
        for (boolean b : a) if (!b) return false;
        return true;
    }

    private interface SlotTask {
        void run(Slot s) throws Exception;
    }

    private static void parallelFor(ExecutorService pool, Slot[] slots, SlotTask task) throws Exception {
        List<Future<?>> fs = new ArrayList<>();
        for (Slot s : slots) fs.add(pool.submit(() -> {
            task.run(s);
            return null;
        }));
        for (Future<?> f : fs) f.get();
    }

    private static String elapsed(long nanos) {
        long s = nanos / 1_000_000_000L;
        return String.format("%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60);
    }
}
