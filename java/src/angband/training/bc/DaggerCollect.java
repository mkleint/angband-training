package angband.training.bc;

import ai.djl.Device;
import ai.djl.Model;
import angband.training.gear.GearEvaluator;
import angband.training.inven.InvenEvaluator;
import angband.training.store.StoreController;

import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.Arrays;

/**
 * Collects On-Policy Expert-Recovery Burst DAgger rollouts: drives Angband with a trained
 * {@link BcPolicyV2} plus mandatory {@link GearEvaluator} (auto-wield) and {@link StoreController}
 * helpers matching evaluation, hands control to the built-in Borg oracle for contiguous dungeon
 * recovery/exploration bursts on danger/stuck/oscillation/probe triggers, and writes standard v3
 * {@code .btr.zst} traces with sequence reset gaps between bursts into {@code --out}.
 */
public final class DaggerCollect {

    private static void usage() {
        System.err.println("""
                usage: DaggerCollect --model PATH --gear-model PATH --store-model PATH [options]
                  --model PATH           REQUIRED: BcPolicyV2 run dir or bc-*.params
                  --gear-model PATH      REQUIRED: GearScorer run dir or gear-*.params (enables --auto-wield by default)
                  --store-model PATH     REQUIRED: StoreController run dir or store-*.params
                  --out DIR              output directory for worker-*.btr.zst + stats (default data-dagger/iter-<timestamp>)
                  --decisions N          stop once N labeled burst decisions are written (default 1000000)
                  --max-games N          safety cap on total games started (default 100000)
                  --parallel P           parallel Angband games / worker trace files (default 12)
                  --burst-len N          base contiguous Borg steps per dungeon burst (default 12)
                  --burst-max N          max burst length when extending active danger recovery (default 24)
                  --context-steps N      student steps prepended before each burst with actionMask=0 to warm up LSTM (default 12; 0 disables)
                  --probe-prob P         per-step dungeon probe burst probability (default 0.004)
                  --burst-cooldown N     student dungeon steps between probe bursts (default 30)
                  --unstick-after N      trigger burst/unstick after N turnless steps (default 12; 0 disables)
                  --max-records-per-game N  cap DAgger records per game for character diversity (default 4000; 0 disables)
                  --temps T1,T2,...      comma-separated temperature schedule cycled across games
                                         (default 1.0,0.8,0.7,0.6,0.5)
                  --record-prompts       also record mid-prompt ESCAPE recovery frames (default: off)
                  --max-actions N        end a game after N actions (default 50000)
                  --stuck N              end a game after N turnless actions (default 300)
                  --escape-after N       student Esc fallback after N unchanged actions (default 20)
                  --device mps|cpu       (default mps)
                  --angband DIR          Angband checkout with built binary (default ../angband)
                  --fixed                play Human Warriors only instead of random characters
                  --no-auto-study        disable automatic spell studying
                  --raw                  when --model is a dir, load bc-*.params instead of bc-ema-*.params
                  --auto-wield           enable auto-wield with --gear-model (default: ON)
                  --no-auto-wield        disable auto-wield
                  --wield-margin X       minimum score gain for auto-wield (default 0.75)
                  --inven-model PATH     optional InvenScorer run dir or inven-*.params
                  --auto-inven           enable active pack equilibrium with --inven-model (default: ON when --inven-model given)
                  --no-auto-inven        disable active pack equilibrium
                  --pickup-margin X      minimum score for auto-inven pickup (default 0.75)
                  --leave-bias X         logit bias added to LEAVE in --store-model (default 0.0)
                  --allow-no-helpers     explicitly allow omitting --gear-model / --store-model (debug/test only)
                  --record N             save key/screen logs for the first N games (default 2)
                  --seed S               base RNG seed (default 1001)
                """);
        System.exit(2);
    }

    public static void main(String[] args) throws Exception {
        Path modelPath = null, gearModelPath = null, storeModelPath = null, invenModelPath = null,
                out = null, angband = Path.of("../angband");
        long targetDecisions = 1_000_000L;
        int maxGames = 100_000, parallel = 12, maxActions = 50_000, stuck = 300, escapeAfter = 20;
        int burstLen = 12, burstMax = 24, contextSteps = 12, burstCooldown = 30, unstickAfter = 12, maxRecordsPerGame = 4000;
        double probeProb = 0.004;
        int record = 2, recordScreens = 300;
        double[] temps = {1.0, 0.8, 0.7, 0.6, 0.5};
        float wieldMargin = 0.75f, leaveBias = 0.0f, pickupMargin = 0.75f;
        String device = "mps";
        boolean fixed = false, autoStudy = true, autoWield = true, autoInven = true, rawWeights = false, recordPrompts = false;
        boolean allowNoHelpers = false;
        long seed = 1001L;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--model" -> modelPath = Path.of(args[++i]);
                case "--out" -> out = Path.of(args[++i]);
                case "--decisions" -> targetDecisions = Long.parseLong(args[++i].replace("_", ""));
                case "--max-games" -> maxGames = Integer.parseInt(args[++i].replace("_", ""));
                case "--parallel" -> parallel = Integer.parseInt(args[++i]);
                case "--burst-len" -> burstLen = Integer.parseInt(args[++i]);
                case "--burst-max" -> burstMax = Integer.parseInt(args[++i]);
                case "--context-steps" -> contextSteps = Math.max(0, Integer.parseInt(args[++i]));
                case "--probe-prob" -> probeProb = Double.parseDouble(args[++i]);
                case "--burst-cooldown" -> burstCooldown = Integer.parseInt(args[++i]);
                case "--unstick-after" -> unstickAfter = Integer.parseInt(args[++i]);
                case "--max-records-per-game" -> maxRecordsPerGame = Integer.parseInt(args[++i].replace("_", ""));
                case "--temps" -> temps = parseTemps(args[++i]);
                case "--record-prompts" -> recordPrompts = true;
                case "--no-record-prompts" -> recordPrompts = false;
                case "--max-actions" -> maxActions = Integer.parseInt(args[++i].replace("_", ""));
                case "--stuck" -> stuck = Integer.parseInt(args[++i]);
                case "--escape-after" -> escapeAfter = Integer.parseInt(args[++i]);
                case "--device" -> device = args[++i];
                case "--angband" -> angband = Path.of(args[++i]);
                case "--fixed" -> fixed = true;
                case "--no-auto-study" -> autoStudy = false;
                case "--raw" -> rawWeights = true;
                case "--gear-model" -> gearModelPath = Path.of(args[++i]);
                case "--auto-wield" -> autoWield = true;
                case "--no-auto-wield" -> autoWield = false;
                case "--wield-margin" -> wieldMargin = Float.parseFloat(args[++i]);
                case "--store-model" -> storeModelPath = Path.of(args[++i]);
                case "--inven-model" -> invenModelPath = Path.of(args[++i]);
                case "--auto-inven" -> autoInven = true;
                case "--no-auto-inven" -> autoInven = false;
                case "--pickup-margin" -> pickupMargin = Float.parseFloat(args[++i]);
                case "--leave-bias" -> leaveBias = Float.parseFloat(args[++i]);
                case "--allow-no-helpers" -> allowNoHelpers = true;
                case "--record" -> record = Integer.parseInt(args[++i]);
                case "--seed" -> seed = Long.parseLong(args[++i]);
                case "-h", "--help" -> usage();
                default -> {
                    System.err.println("error: unknown option " + args[i]);
                    usage();
                }
            }
        }
        if (modelPath == null) {
            System.err.println("error: --model is required");
            usage();
        }
        if (!allowNoHelpers && (gearModelPath == null || storeModelPath == null)) {
            System.err.println("error: --gear-model and --store-model are mandatory for DAgger collection "
                    + "(prevents Town/store/gear distribution mismatch; pass --allow-no-helpers only for debug tests)");
            System.exit(2);
        }
        if (gearModelPath != null && !Files.exists(gearModelPath)) {
            System.err.println("error: --gear-model path does not exist: " + gearModelPath);
            System.exit(2);
        }
        if (storeModelPath != null && !Files.exists(storeModelPath)) {
            System.err.println("error: --store-model path does not exist: " + storeModelPath);
            System.exit(2);
        }
        if (invenModelPath != null && !Files.exists(invenModelPath)) {
            System.err.println("error: --inven-model path does not exist: " + invenModelPath);
            System.exit(2);
        }
        if (burstLen <= 0) throw new IllegalArgumentException("--burst-len must be > 0");
        if (burstMax < burstLen) burstMax = burstLen;

        if (out == null) {
            out = Path.of("data-dagger", "iter-" + LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss")));
        }
        Files.createDirectories(out);
        Files.writeString(out.resolve("run.txt"), "args: " + String.join(" ", args) + "\n");

        Device dev = "mps".equals(device) ? Device.of("mps", 0) : Device.fromName(device);
        System.out.printf("DaggerCollect (burst) -> %s (target %,d decisions, parallel=%d, burst=%d..%d, context=%d, probe=%.4f, cooldown=%d, unstick=%d, cap=%d/game, temps=%s, seed=%d)%n",
                out, targetDecisions, parallel, burstLen, burstMax, contextSteps, probeProb, burstCooldown, unstickAfter,
                maxRecordsPerGame, Arrays.toString(temps), seed);

        try (Model model = BcPlay.loadModel(modelPath, dev, rawWeights);
             GearEvaluator gear = gearModelPath != null ? GearEvaluator.load(gearModelPath, Device.cpu()) : null;
             InvenEvaluator inven = invenModelPath != null ? InvenEvaluator.load(invenModelPath, Device.cpu()) : null;
             StoreController storeCtrl = storeModelPath != null ? StoreController.load(storeModelPath, Device.cpu()) : null) {
            boolean useAutoWield = autoWield && gear != null;
            boolean useAutoInven = autoInven && inven != null;
            if (gear != null) System.out.printf("gear model %s on %s (auto-wield=%s, margin=%.2f)%n", gearModelPath, gear.device(), useAutoWield, wieldMargin);
            if (inven != null) System.out.printf("inven model %s on %s (auto-inven=%s, pickup-margin=%.2f)%n", invenModelPath, inven.device(), useAutoInven, pickupMargin);
            if (storeCtrl != null) System.out.printf("store model %s on %s (leave-bias=%.2f)%n", storeModelPath, storeCtrl.device(), leaveBias);
            BcPlay.DaggerConfig cfg = new BcPlay.DaggerConfig(out, targetDecisions, burstLen, burstMax,
                    probeProb, burstCooldown, unstickAfter, maxRecordsPerGame, temps, recordPrompts, contextSteps);
            BcPlay.runDagger(model, gear, useAutoWield, wieldMargin, inven, useAutoInven, pickupMargin,
                    storeCtrl, leaveBias, angband, out,
                    maxGames, parallel, maxActions, stuck, escapeAfter, record, recordScreens,
                    fixed, autoStudy, seed, cfg);
        }
    }

    private static double[] parseTemps(String s) {
        String[] parts = s.split(",");
        double[] out = new double[parts.length];
        for (int i = 0; i < parts.length; i++) {
            out[i] = Double.parseDouble(parts[i].trim());
        }
        if (out.length == 0) throw new IllegalArgumentException("empty --temps");
        return out;
    }

    private DaggerCollect() {
    }
}
