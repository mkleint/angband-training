package angband.training.rl;

import ai.djl.Device;
import ai.djl.Model;
import angband.training.bc.BcPlay;
import angband.training.gear.GearEvaluator;
import angband.training.store.StoreController;

import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.Arrays;

/**
 * Collects Phase 4B outcome-weighted self-play (ReST / AWR) rollouts: drives Angband autonomously
 * with {@link angband.training.bc.BcPolicyV2} plus optional {@link GearEvaluator} (auto-wield) and
 * {@link StoreController} helpers, queries read-only C telemetry for exact progression & readiness
 * scoring, and writes standard v3 {@code worker-NN.btr.zst} traces alongside aligned
 * {@code worker-NN.btr.zst.rlw} per-step ReST weight and Monte-Carlo return sidecars.
 */
public final class SelfPlayCollect {

    private static void usage() {
        System.err.println("""
                usage: SelfPlayCollect --model PATH [options]
                  --model PATH           REQUIRED: BcPolicyV2 run dir or bc-*.params
                  --gear-model PATH      optional GearScorer run dir or gear-*.params (enables --auto-wield by default)
                  --store-model PATH     optional StoreController run dir or store-*.params
                  --out DIR              output directory for worker-*.btr.zst + .rlw + stats
                                         (default data-rl/iter-<timestamp>)
                  --decisions N          stop once N self-play steps are written (default 2000000)
                  --max-games N          safety cap on total games started (default 100000)
                  --parallel P           parallel Angband games / worker trace files (default 12)
                  --temps T1,T2,...      comma-separated temperature schedule cycled across games
                                         (default 1.0,1.0,0.85,0.7)
                  --max-actions N        end a game after N actions (default 50000)
                  --stuck N              end a game after N turnless actions (default 300)
                  --escape-after N       Esc fallback after N unchanged actions (default 20)
                  --device mps|cpu       (default mps)
                  --angband DIR          Angband checkout with built binary (default ../angband)
                  --fixed                play Human Warriors only instead of random characters
                  --no-auto-study        disable automatic spell studying
                  --raw                  when --model is a dir, load bc-*.params instead of bc-ema-*.params
                  --auto-wield           enable auto-wield with --gear-model (default: ON when gear model given)
                  --no-auto-wield        disable auto-wield
                  --wield-margin X       minimum score gain for auto-wield (default 0.75)
                  --leave-bias X         logit bias added to LEAVE in --store-model (default 0.0)
                  --record N             save key/screen logs for the first N games (default 2)
                  --seed S               base RNG seed (default 4001)
                """);
        System.exit(2);
    }

    public static void main(String[] args) throws Exception {
        Path modelPath = null, gearModelPath = null, storeModelPath = null, out = null, angband = Path.of("../angband");
        long targetDecisions = 2_000_000L;
        int maxGames = 100_000, parallel = 12, maxActions = 50_000, stuck = 300, escapeAfter = 20;
        int record = 2, recordScreens = 300;
        double[] temps = {1.0, 1.0, 0.85, 0.7};
        float wieldMargin = 0.75f, leaveBias = 0.0f;
        String device = "mps";
        boolean fixed = false, autoStudy = true, autoWield = true, rawWeights = false;
        long seed = 4001L;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--model" -> modelPath = Path.of(args[++i]);
                case "--out" -> out = Path.of(args[++i]);
                case "--decisions" -> targetDecisions = Long.parseLong(args[++i].replace("_", ""));
                case "--max-games" -> maxGames = Integer.parseInt(args[++i].replace("_", ""));
                case "--parallel" -> parallel = Integer.parseInt(args[++i]);
                case "--temps" -> temps = parseTemps(args[++i]);
                case "--max-actions" -> maxActions = Integer.parseInt(args[++i].replace("_", ""));
                case "--stuck" -> stuck = Integer.parseInt(args[++i]);
                case "--escape-after" -> escapeAfter = Integer.parseInt(args[++i]);
                case "--device" -> device = args[++i];
                case "--angband" -> angband = Path.of(args[++i]);
                case "--fixed" -> fixed = true;
                case "--no-auto-study" -> autoStudy = false;
                case "--raw" -> rawWeights = true;
                case "--gear-model" -> gearModelPath = "none".equals(args[++i]) ? null : Path.of(args[i]);
                case "--auto-wield" -> autoWield = true;
                case "--no-auto-wield" -> autoWield = false;
                case "--wield-margin" -> wieldMargin = Float.parseFloat(args[++i]);
                case "--store-model" -> storeModelPath = "none".equals(args[++i]) ? null : Path.of(args[i]);
                case "--leave-bias" -> leaveBias = Float.parseFloat(args[++i]);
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
        if (gearModelPath != null && !Files.exists(gearModelPath)) {
            System.err.println("error: --gear-model path does not exist: " + gearModelPath);
            System.exit(2);
        }
        if (storeModelPath != null && !Files.exists(storeModelPath)) {
            System.err.println("error: --store-model path does not exist: " + storeModelPath);
            System.exit(2);
        }

        if (out == null) {
            out = Path.of("data-rl", "iter-" + LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss")));
        }
        Files.createDirectories(out);
        Files.writeString(out.resolve("run.txt"), "args: " + String.join(" ", args) + "\n");

        Device dev = "mps".equals(device) ? Device.of("mps", 0) : Device.fromName(device);
        System.out.printf("SelfPlayCollect (Phase 4B) -> %s (target %,d steps, parallel=%d, temps=%s, fixed=%s, seed=%d)%n",
                out, targetDecisions, parallel, Arrays.toString(temps), fixed, seed);

        try (Model model = BcPlay.loadModel(modelPath, dev, rawWeights);
             GearEvaluator gear = gearModelPath != null ? GearEvaluator.load(gearModelPath, dev) : null;
             StoreController storeCtrl = storeModelPath != null ? StoreController.load(storeModelPath, dev) : null) {
            boolean useAutoWield = autoWield && gear != null;
            if (gear != null) System.out.printf("gear model %s (auto-wield=%s, margin=%.2f)%n", gearModelPath, useAutoWield, wieldMargin);
            if (storeCtrl != null) System.out.printf("store model %s (leave-bias=%.2f)%n", storeModelPath, leaveBias);
            BcPlay.SelfPlayConfig cfg = new BcPlay.SelfPlayConfig(out, targetDecisions, temps);
            BcPlay.runSelfPlay(model, gear, useAutoWield, wieldMargin, storeCtrl, leaveBias, angband, out,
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

    private SelfPlayCollect() {
    }
}
