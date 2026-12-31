package angband.training.skill;

import angband.training.AngbandEnv.PanelOffset;
import angband.training.MpsAutoreleasePool;
import angband.training.Snapshot;
import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.nav.FloorMemory;
import angband.training.nav.FloorSummary;
import angband.training.nav.NavContext;
import angband.training.nav.NavExecutor;
import angband.training.nav.NavSkill;
import angband.training.nav.NavStep;
import angband.training.nav.PackInfo;
import angband.training.skill.SkillExampleExtractor.SkillExample;
import angband.training.store.StoreScreen;
import angband.training.store.TownMemory;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Parameter;
import ai.djl.training.DefaultTrainingConfig;
import ai.djl.training.GradientCollector;
import ai.djl.training.ParameterStore;
import ai.djl.training.Trainer;
import ai.djl.training.loss.Loss;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.Tracker;
import ai.djl.util.Pair;

import java.io.IOException;
import java.io.PrintWriter;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/**
 * Trains {@link SkillPolicy} with masked cross-entropy over {@link NavSkill} on {@code .skil.gz}
 * datasets extracted by {@link SkillExampleExtractor}.
 *
 * <p>Usage: SkillTrain [options] --data DIR
 */
public final class SkillTrain {

    private static void usage() {
        System.err.println("""
                usage: SkillTrain [options]
                  --data DIR                dir containing train.skil.gz and val.skil.gz (default runs/skill-data-v1)
                  --out DIR                 output dir (default runs/skill-<timestamp>)
                  --probe-only PATH         skip training and run qualitative sanity probes on an existing checkpoint
                  --device mps|cpu          training device (default mps)
                  --epochs N                training epochs (default 25)
                  --batch B                 minibatch size (default 512)
                  --lr X                    initial Adam learning rate (default 1e-3)
                  --class-weight-power P    dampened inverse-frequency power 0..0.5 (default 0.0 = uniform)
                  --class-weight-cap C      max per-class weight multiplier (default 4.0)
                  --rest-weight W           multiplier for 1-shot SAFE_REST loss weight (default 3.5)
                  --seed S                  RNG seed (default 1)
                """);
        System.exit(2);
    }

    /**
     * Paged in-memory dataset ({@code 65,536} examples per page ≈ 26 MB/page) so 14M+ examples
     * load with zero array-doubling peak overhead (~5.6 GB total for 14M examples).
     */
    private static final class PagedDataset {
        static final int PAGE_SHIFT = 16;
        static final int PAGE_SIZE = 1 << PAGE_SHIFT;
        static final int PAGE_MASK = PAGE_SIZE - 1;

        final int n;
        final float[][] feats;    // [numPages][PAGE_SIZE * FEAT_DIM]
        final byte[][] race;      // [numPages][PAGE_SIZE]
        final byte[][] cls;       // [numPages][PAGE_SIZE]
        final short[][] maskBits; // [numPages][PAGE_SIZE]
        final byte[][] label;     // [numPages][PAGE_SIZE]
        final long[] classCounts = new long[NavSkill.NUM_SKILLS];

        PagedDataset(int n, float[][] feats, byte[][] race, byte[][] cls, short[][] maskBits, byte[][] label) {
            this.n = n;
            this.feats = feats;
            this.race = race;
            this.cls = cls;
            this.maskBits = maskBits;
            this.label = label;
            for (int i = 0; i < n; i++) {
                int y = label[i >>> PAGE_SHIFT][i & PAGE_MASK] & 0xFF;
                if (y < NavSkill.NUM_SKILLS) classCounts[y]++;
            }
        }
    }

    private static PagedDataset loadPaged(Path file) throws IOException {
        int fd = SkillFeatureEncoder.FEAT_DIM;
        int ps = PagedDataset.PAGE_SIZE;
        java.util.List<float[]> featsPages = new java.util.ArrayList<>();
        java.util.List<byte[]> racePages = new java.util.ArrayList<>();
        java.util.List<byte[]> clsPages = new java.util.ArrayList<>();
        java.util.List<short[]> maskPages = new java.util.ArrayList<>();
        java.util.List<byte[]> labelPages = new java.util.ArrayList<>();

        float[] curF = null;
        byte[] curR = null, curC = null, curY = null;
        short[] curM = null;
        int n = 0;

        try (SkillExampleExtractor.ExampleReader r = SkillExampleExtractor.openReader(file)) {
            SkillExample ex;
            while ((ex = r.next()) != null) {
                if (!ex.isLabelLegal()) continue;
                int slot = n & PagedDataset.PAGE_MASK;
                if (slot == 0) {
                    curF = new float[ps * fd];
                    curR = new byte[ps];
                    curC = new byte[ps];
                    curM = new short[ps];
                    curY = new byte[ps];
                    featsPages.add(curF);
                    racePages.add(curR);
                    clsPages.add(curC);
                    maskPages.add(curM);
                    labelPages.add(curY);
                }
                System.arraycopy(ex.feats(), 0, curF, slot * fd, fd);
                curR[slot] = (byte) ex.raceId();
                curC[slot] = (byte) ex.classId();
                curM[slot] = (short) ex.legalMaskBits();
                curY[slot] = (byte) ex.label();
                n++;
            }
        }
        return new PagedDataset(
                n,
                featsPages.toArray(new float[0][]),
                racePages.toArray(new byte[0][]),
                clsPages.toArray(new byte[0][]),
                maskPages.toArray(new short[0][]),
                labelPages.toArray(new byte[0][]));
    }

    public static void main(String[] args) throws Exception {
        Path dataDir = Path.of("runs/skill-data-v1");
        Path out = null;
        Path probeOnly = null;
        String device = "mps";
        int epochs = 25;
        int batch = 512;
        float lr = 1e-3f;
        float classWeightPower = 0.0f;
        float classWeightCap = 4.0f;
        float restWeight = 3.5f;
        long seed = 1L;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--data" -> dataDir = Path.of(args[++i]);
                case "--out" -> out = Path.of(args[++i]);
                case "--probe-only" -> probeOnly = Path.of(args[++i]);
                case "--device" -> device = args[++i];
                case "--epochs" -> epochs = Integer.parseInt(args[++i]);
                case "--batch" -> batch = Integer.parseInt(args[++i]);
                case "--lr" -> lr = Float.parseFloat(args[++i]);
                case "--class-weight-power" -> classWeightPower = Float.parseFloat(args[++i]);
                case "--class-weight-cap" -> classWeightCap = Float.parseFloat(args[++i]);
                case "--rest-weight" -> restWeight = Float.parseFloat(args[++i]);
                case "--seed" -> seed = Long.parseLong(args[++i]);
                case "-h", "--help" -> usage();
                default -> usage();
            }
        }

        if (probeOnly != null) {
            System.out.println("=== Qualitative SkillPolicy Sanity Probes (" + probeOnly + " on cpu) ===");
            try (SkillEvaluator eval = SkillEvaluator.load(probeOnly, Device.cpu())) {
                runSanityProbes(eval);
            }
            return;
        }

        Device dev = "mps".equals(device) ? Device.of("mps", 0) : Device.fromName(device);
        if (out == null) {
            out = Path.of("runs", "skill-" + LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss")));
        }
        Files.createDirectories(out);
        Files.writeString(out.resolve("run.txt"), "args: " + String.join(" ", args) + "\n");

        System.out.println("loading skill examples from " + dataDir + "...");
        PagedDataset train = loadPaged(dataDir.resolve("train.skil.gz"));
        PagedDataset val = loadPaged(dataDir.resolve("val.skil.gz"));
        System.out.printf("train: %,d examples, val: %,d examples (featDim=%d, skills=%d)%n",
                train.n, val.n, SkillFeatureEncoder.FEAT_DIM, NavSkill.NUM_SKILLS);
        if (train.n == 0 || val.n == 0) {
            throw new IllegalStateException("Empty train or val skill dataset in " + dataDir);
        }

        float[] classWeights = computeClassWeights(train.classCounts, train.n, classWeightPower, classWeightCap);
        if (restWeight != 1.0f) {
            classWeights[NavSkill.SAFE_REST.ordinal()] *= restWeight;
        }
        if (classWeightPower > 0f || restWeight != 1.0f) {
            System.out.printf("class weights (power=%.2f, cap=%.1f, restWeight=%.2f):%n",
                    classWeightPower, classWeightCap, restWeight);
            for (NavSkill sk : NavSkill.values()) {
                if (train.classCounts[sk.ordinal()] > 0) {
                    System.out.printf("  %-20s count=%,9d  weight=%.3f%n",
                            sk.name(), train.classCounts[sk.ordinal()], classWeights[sk.ordinal()]);
                }
            }
        }

        long totalSteps = (long) epochs * ((train.n + batch - 1) / batch);
        Tracker lrTracker = Tracker.cosine()
                .setBaseValue(lr)
                .optFinalValue(lr * 0.05f)
                .setMaxUpdates((int) Math.max(1, Math.min(Integer.MAX_VALUE, totalSteps)))
                .build();

        try (Model model = Model.newInstance("skill", dev)) {
            SkillPolicy policy = new SkillPolicy();
            model.setBlock(policy);
            DefaultTrainingConfig cfg = new DefaultTrainingConfig(Loss.l2Loss())
                    .optDevices(new Device[] {dev})
                    .optOptimizer(Optimizer.adam().optLearningRateTracker(lrTracker).optClipGrad(1.0f).build());

            EvalResult bestEval = null;
            int bestEpoch = 0;

            try (Trainer trainer = model.newTrainer(cfg);
                 PrintWriter csv = new PrintWriter(Files.newBufferedWriter(out.resolve("metrics.csv")))) {
                trainer.initialize(
                        new Shape(1, SkillFeatureEncoder.FEAT_DIM),
                        new Shape(1),
                        new Shape(1),
                        new Shape(1, NavSkill.NUM_SKILLS));

                long params = 0;
                for (Pair<String, Parameter> p : policy.getParameters()) {
                    params += p.getValue().getArray().size();
                }
                System.out.printf("SkillPolicy: %,d parameters on %s, %d epochs, batch %d, lr %.1e%n",
                        params, dev, epochs, batch, lr);

                csv.println("epoch,train_loss,train_acc,val_loss,val_acc,val_macro_acc,seconds");
                ParameterStore ps = new ParameterStore(trainer.getManager(), false);
                Random rng = new Random(seed);
                int[] perm = new int[train.n];
                for (int i = 0; i < perm.length; i++) perm[i] = i;

                double bestLoss = Double.POSITIVE_INFINITY;
                long t0 = System.nanoTime();
                for (int ep = 1; ep <= epochs; ep++) {
                    shuffle(perm, rng);
                    double trLossSum = 0.0;
                    long trCorrect = 0;

                    for (int off = 0; off < perm.length; off += batch) {
                        int n = Math.min(batch, perm.length - off);
                        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
                             NDManager sub = trainer.getManager().newSubManager(dev);
                             GradientCollector gc = trainer.newGradientCollector()) {
                            BatchTensors bt = buildBatch(train, perm, off, n, classWeights, sub);
                            NDArray logits = policy.forward(ps, bt.inputs, true).singletonOrThrow();
                            NDArray logP = logits.logSoftmax(1);
                            NDArray picked = logP.gather(bt.targets.expandDims(1), 1).squeeze(1);
                            NDArray loss = picked.neg().mul(bt.weights).sum().div(bt.weights.sum());
                            gc.backward(loss);
                            trainer.step();

                            trLossSum += loss.getFloat() * n;
                            trCorrect += logits.argMax(1).eq(bt.targets).sum().getLong();
                        }
                    }

                    EvalResult ev = evaluate(val, batch, policy, ps, trainer.getManager(), dev);
                    double sec = (System.nanoTime() - t0) / 1e9;
                    double trLoss = trLossSum / Math.max(1, train.n);
                    double trAcc = 100.0 * trCorrect / Math.max(1, train.n);

                    String marker = "";
                    if (ev.loss <= bestLoss) {
                        bestLoss = ev.loss;
                        bestEval = ev;
                        bestEpoch = ep;
                        model.setProperty("Epoch", String.valueOf(ep));
                        model.setProperty("FeatDim", String.valueOf(policy.featDim()));
                        model.save(out, "skill");
                        marker = " *";
                    }
                    System.out.printf("ep %2d/%d  tr_loss %.4f acc %5.2f%% | val_loss %.4f acc %5.2f%% macro %5.2f%%  (%.1fs)%s%n",
                            ep, epochs, trLoss, trAcc, ev.loss, ev.acc(), ev.macroAcc(), sec, marker);
                    csv.printf(Locale.ROOT, "%d,%.5f,%.3f,%.5f,%.3f,%.3f,%.1f%n",
                            ep, trLoss, trAcc, ev.loss, ev.acc(), ev.macroAcc(), sec);
                    csv.flush();
                }
            }

            if (bestEval != null) {
                System.out.printf("%n=== Best Checkpoint Validation Breakdown (epoch %d, val_loss=%.4f, val_acc=%.2f%%, macro_acc=%.2f%%) ===%n",
                        bestEpoch, bestEval.loss, bestEval.acc(), bestEval.macroAcc());
                bestEval.printReport();
            }

            System.out.println("\n=== Qualitative SkillPolicy Sanity Probes (best checkpoint loaded on CPU) ===");
            try (SkillEvaluator cpuEval = SkillEvaluator.load(out, Device.cpu())) {
                runSanityProbes(cpuEval);
            }
        }
    }

    private static float[] computeClassWeights(long[] counts, int total, float power, float cap) {
        float[] w = new float[NavSkill.NUM_SKILLS];
        Arrays.fill(w, 1.0f);
        if (power <= 0f || total <= 0) return w;
        int activeClasses = 0;
        for (long c : counts) if (c > 0) activeClasses++;
        if (activeClasses == 0) return w;
        double meanFreq = 1.0 / activeClasses;
        for (int i = 0; i < NavSkill.NUM_SKILLS; i++) {
            if (counts[i] > 0) {
                double freq = (double) counts[i] / total;
                double raw = Math.pow(meanFreq / freq, power);
                w[i] = (float) Math.max(0.25, Math.min(cap, raw));
            }
        }
        return w;
    }

    private record BatchTensors(NDList inputs, NDArray targets, NDArray weights) {}

    private static BatchTensors buildBatch(PagedDataset ds, int[] perm, int off, int n,
            float[] classWeights, NDManager m) {
        int fd = SkillFeatureEncoder.FEAT_DIM;
        int ns = NavSkill.NUM_SKILLS;
        float[] feats = new float[n * fd];
        long[] race = new long[n];
        long[] cls = new long[n];
        float[] mask = new float[n * ns];
        long[] targets = new long[n];
        float[] weights = new float[n];

        for (int i = 0; i < n; i++) {
            int idx = perm != null ? perm[off + i] : (off + i);
            int pg = idx >>> PagedDataset.PAGE_SHIFT;
            int sl = idx & PagedDataset.PAGE_MASK;
            System.arraycopy(ds.feats[pg], sl * fd, feats, i * fd, fd);
            race[i] = ds.race[pg][sl] & 0xFF;
            cls[i] = ds.cls[pg][sl] & 0xFF;
            int mb = ds.maskBits[pg][sl] & 0xFFFF;
            SkillFeatureEncoder.unpackLegalMask(mb, mask, i * ns);
            int y = ds.label[pg][sl] & 0xFF;
            targets[i] = y;
            weights[i] = classWeights != null ? classWeights[y] : 1.0f;
        }
        NDList inputs = new NDList(
                m.create(feats, new Shape(n, fd)),
                m.create(race, new Shape(n)),
                m.create(cls, new Shape(n)),
                m.create(mask, new Shape(n, ns)));
        return new BatchTensors(inputs, m.create(targets, new Shape(n)), m.create(weights, new Shape(n)));
    }

    private static final class EvalResult {
        double loss;
        long total, correct;
        final long[] classTot = new long[NavSkill.NUM_SKILLS];
        final long[] classCor = new long[NavSkill.NUM_SKILLS];
        final long[] predTot = new long[NavSkill.NUM_SKILLS];
        final long[][] conf = new long[NavSkill.NUM_SKILLS][NavSkill.NUM_SKILLS];

        double acc() {
            return 100.0 * correct / Math.max(1L, total);
        }

        double macroAcc() {
            double sum = 0.0;
            int k = 0;
            for (int i = 0; i < NavSkill.NUM_SKILLS; i++) {
                if (classTot[i] > 0) {
                    sum += 100.0 * classCor[i] / classTot[i];
                    k++;
                }
            }
            return k > 0 ? sum / k : 0.0;
        }

        void printReport() {
            System.out.printf("%-20s %9s %7s %9s %8s  top confusions%n",
                    "Skill", "val_cnt", "share%", "pred_cnt", "val_acc");
            System.out.println("-".repeat(86));
            for (NavSkill sk : NavSkill.values()) {
                int i = sk.ordinal();
                if (classTot[i] == 0 && predTot[i] == 0) continue;
                double share = 100.0 * classTot[i] / Math.max(1L, total);
                double acc = classTot[i] > 0 ? 100.0 * classCor[i] / classTot[i] : 0.0;
                // Find top-2 wrong predictions for this true class
                int best1 = -1, best2 = -1;
                for (int j = 0; j < NavSkill.NUM_SKILLS; j++) {
                    if (j == i || conf[i][j] == 0) continue;
                    if (best1 < 0 || conf[i][j] > conf[i][best1]) {
                        best2 = best1;
                        best1 = j;
                    } else if (best2 < 0 || conf[i][j] > conf[i][best2]) {
                        best2 = j;
                    }
                }
                StringBuilder cStr = new StringBuilder();
                if (best1 >= 0) {
                    cStr.append(NavSkill.values()[best1].name()).append(':').append(conf[i][best1]);
                }
                if (best2 >= 0) {
                    cStr.append(", ").append(NavSkill.values()[best2].name()).append(':').append(conf[i][best2]);
                }
                System.out.printf("%-20s %,9d %6.2f%% %,9d %7.2f%%  %s%n",
                        sk.name(), classTot[i], share, predTot[i], acc, cStr);
            }
        }
    }

    private static EvalResult evaluate(PagedDataset val, int batch, SkillPolicy policy,
            ParameterStore ps, NDManager root, Device dev) {
        EvalResult ev = new EvalResult();
        double lossSum = 0.0;
        for (int off = 0; off < val.n; off += batch) {
            int n = Math.min(batch, val.n - off);
            try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
                 NDManager sub = root.newSubManager(dev)) {
                BatchTensors bt = buildBatch(val, null, off, n, null, sub);
                NDArray logits = policy.forward(ps, bt.inputs, false).singletonOrThrow();
                NDArray logP = logits.logSoftmax(1);
                NDArray nll = logP.gather(bt.targets.expandDims(1), 1).squeeze(1).neg();
                lossSum += nll.sum().getFloat();
                long[] preds = logits.argMax(1).toLongArray();
                for (int i = 0; i < n; i++) {
                    int idx = off + i;
                    int y = val.label[idx >>> PagedDataset.PAGE_SHIFT][idx & PagedDataset.PAGE_MASK] & 0xFF;
                    int p = (int) preds[i];
                    ev.total++;
                    ev.classTot[y]++;
                    ev.predTot[p]++;
                    ev.conf[y][p]++;
                    if (p == y) {
                        ev.correct++;
                        ev.classCor[y]++;
                    }
                }
            }
        }
        ev.loss = lossSum / Math.max(1L, ev.total);
        return ev;
    }

    // =========================================================================
    // Qualitative Sanity Probes
    // =========================================================================

    public static int[] runSanityProbes(SkillEvaluator eval) {
        int[] tally = {0, 0};

        // Probe 1A vs 1B: Fragile clvl 1 Mage on explored L1 vs Prepared clvl 6 Warrior on explored L1
        ProbeCase fragileMage = buildDungeonProbe(
                CombatCalc.RACE_HIGH_ELF, CombatCalc.CLASS_MAGE,
                1, 1, 1, 10, 10, 8, 8, 120, 7500, 900, 1500,
                new String[] {"a) a Ration of Food   0.8 lb"},
                new String[] {
                        "a) Wielding      a Dagger (1d4) (+0,+0)",
                        "f) Light source  a Wooden Torch (3500 turns)"
                },
                "################",
                "#<.....@......>#",
                "################");
        ProbeResult r1a = scoreProbe(eval, fragileMage);
        System.out.println("1a. Fragile clvl 1 Mage on explored L1 (10/10 HP, 120 AU, 0 cures, < and > known): " + r1a);

        ProbeCase prepWarrior = buildDungeonProbe(
                CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                1, 1, 6, 75, 75, 0, 0, 40, 9000, 900, 1500,
                new String[] {
                        "a) 5 Rations of Food   4.0 lb",
                        "b) 6 Potions of Cure Light Wounds   2.4 lb",
                        "c) 5 Scrolls of Phase Door   2.5 lb",
                        "d) 2 Potions of Neutralize Poison   0.8 lb"
                },
                new String[] {
                        "a) Wielding      a Long Sword (2d5) (+3,+4)",
                        "f) Light source  a Wooden Torch (4500 turns)",
                        "g) On body       Soft Leather Armour [8,+2]",
                        "i) On arms       a Small Metal Shield [5,+1]"
                },
                "################",
                "#<.....@......>#",
                "################");
        ProbeResult r1b = scoreProbe(eval, prepWarrior);
        System.out.println("1b. Prepared clvl 6 Warrior on explored L1 (75/75 HP, 5 food, heals/escapes, < and > known): " + r1b);
        float pDownMage = r1a.probs[NavSkill.GOTO_DOWN_STAIRS.ordinal()];
        float pDownWarr = r1b.probs[NavSkill.GOTO_DOWN_STAIRS.ordinal()];
        check(tally, String.format("Prepared Warrior P(DOWN)=%.3f > Fragile Mage P(DOWN)=%.3f", pDownWarr, pDownMage),
                pDownWarr > pDownMage);

        // Probe 2: Out-of-food character at Depth 4 (0 food, FOOD=1800, <, >, frontier all reachable) -> GOTO_UP_STAIRS
        ProbeCase outOfFood = buildDungeonProbe(
                CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                4, 4, 8, 90, 90, 0, 0, 200, 1800, 450, 800,
                new String[] {"a) 3 Potions of Cure Light Wounds   1.2 lb"},
                new String[] {
                        "a) Wielding      a Long Sword (2d5) (+3,+4)",
                        "f) Light source  a Wooden Torch (4000 turns)"
                },
                "################",
                "#<.....@..>...  ",
                "################");
        ProbeResult r2 = scoreProbe(eval, outOfFood);
        System.out.println("2. Out-of-food at Depth 4 (0 food, FOOD=1800, <, >, frontier reachable): " + r2);
        check(tally, "Out-of-food Depth 4 -> GOTO_UP_STAIRS", r2.best == NavSkill.GOTO_UP_STAIRS);

        // Probe 3a: Wounded & stocked mid-floor (35/65 HP, 3 CLW, 4 rations, safe tile, SAFE_REST + EXPLORE + < legal) -> SAFE_REST
        ProbeCase woundedStocked = buildDungeonProbe(
                CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                3, 3, 6, 35, 65, 0, 0, 80, 7500, 450, 600,
                new String[] {
                        "a) 4 Rations of Food   3.2 lb",
                        "b) 3 Potions of Cure Light Wounds   1.2 lb"
                },
                new String[] {
                        "a) Wielding      a Long Sword (2d5) (+2,+2)",
                        "f) Light source  a Wooden Torch (4000 turns)"
                },
                "############################################",
                "#<............................@...........  ",
                "############################################");
        ProbeResult r3a = scoreProbe(eval, woundedStocked);
        System.out.println("3a. Wounded & stocked (35/65 HP, 3 CLW, 4 rations, SAFE_REST + EXPLORE + < legal): " + r3a);
        check(tally, "Wounded & stocked safe tile -> SAFE_REST", r3a.best == NavSkill.SAFE_REST);

        // Probe 3b: Critically wounded & 0 heals (18/65 HP, 0 CLW, 4 rations, < + EXPLORE + SAFE_REST legal) -> < or SAFE_REST
        ProbeCase woundedDepleted = buildDungeonProbe(
                CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                3, 3, 6, 18, 65, 0, 0, 80, 7500, 450, 600,
                new String[] {"a) 4 Rations of Food   3.2 lb"},
                new String[] {
                        "a) Wielding      a Long Sword (2d5) (+2,+2)",
                        "f) Light source  a Wooden Torch (4000 turns)"
                },
                "################",
                "#<.....@......  ",
                "################");
        ProbeResult r3b = scoreProbe(eval, woundedDepleted);
        System.out.println("3b. Critically wounded & 0 heals (18/65 HP, 0 CLW, 4 rations, < legal): " + r3b);
        check(tally, "Critically wounded & 0 heals -> GOTO_UP_STAIRS or SAFE_REST",
                r3b.best == NavSkill.GOTO_UP_STAIRS || r3b.best == NavSkill.SAFE_REST);

        // Probe 4A: Town character with 0 food and 80 AU (TOWN_SHOP_0 & GOTO_DOWN_STAIRS known) -> TOWN_SHOP_0
        ProbeCase townHungry = buildTownProbe(
                CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                3, 3, 45, 45, 80, 6000, 0, 5,
                new String[] {},
                new String[] {
                        "a) Wielding      a Dagger (1d4) (+0,+0)",
                        "f) Light source  a Wooden Torch (3500 turns)"
                },
                false);
        ProbeResult r4a = scoreProbe(eval, townHungry);
        System.out.println("4a. Town (0 food, 80 AU, TOWN_SHOP_0 & > known): " + r4a);
        check(tally, "Town 0 food + 80 AU -> TOWN_SHOP_0", r4a.best == NavSkill.TOWN_SHOP_0);

        // Probe 4B: Town character fully stocked with stores 0..5 visited (reflecting runtime effectiveLegalMask)
        int mainStoresVisited = (1 << StoreScreen.STORE_GENERAL)
                | (1 << StoreScreen.STORE_ARMOR)
                | (1 << StoreScreen.STORE_WEAPON)
                | (1 << StoreScreen.STORE_BOOK)
                | (1 << StoreScreen.STORE_ALCHEMY)
                | (1 << StoreScreen.STORE_MAGIC);
        ProbeCase townStockedRaw = buildTownProbe(
                CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                5, 3, 65, 65, 25, 9500, mainStoresVisited, 30,
                new String[] {
                        "a) 6 Rations of Food   4.8 lb",
                        "b) 3 Wooden Torches (5000 turns)   6.6 lb",
                        "c) 5 Potions of Cure Light Wounds   2.0 lb",
                        "d) 6 Scrolls of Phase Door   3.0 lb"
                },
                new String[] {
                        "a) Wielding      a Long Sword (2d5) (+3,+4)",
                        "f) Light source  a Wooden Torch (4500 turns)",
                        "g) On body       Soft Leather Armour [8,+2]"
                },
                false);
        boolean[] effTownMask = LearnedNavPlanner.effectiveLegalMask(townStockedRaw.ctx);
        ProbeResult r4bRaw = scoreProbe(eval, townStockedRaw);
        ProbeResult r4bEff = scoreProbe(eval, new ProbeCase(townStockedRaw.ctx, effTownMask));
        System.out.println("4b. Town (stocked, stores 0..5 visited, 25 AU) effMask=" + r4bEff + " | raw=" + r4bRaw);
        check(tally, "Town stocked (effectiveLegalMask) -> GOTO_DOWN_STAIRS", r4bEff.best == NavSkill.GOTO_DOWN_STAIRS);

        // Probe 5a vs 5b: Early-floor DiveReadiness (clvl 1 High-Elf Mage on L1 with frontiers -> EXPLORE;
        // clvl 6 stocked Warrior on explored L1 -> GOTO_DOWN_STAIRS)
        ProbeCase earlyMage = buildDungeonProbe(
                CombatCalc.RACE_HIGH_ELF, CombatCalc.CLASS_MAGE,
                1, 1, 1, 10, 10, 8, 8, 80, 7500, 180, 200,
                new String[] {"a) 2 Rations of Food   1.6 lb"},
                new String[] {
                        "a) Wielding      a Dagger (1d4) (+0,+0)",
                        "f) Light source  a Wooden Torch (3500 turns)"
                },
                "################",
                "#<.....@..>...  ",
                "################");
        ProbeResult r5a = scoreProbe(eval, earlyMage);
        System.out.println("5a. Early clvl 1 High-Elf Mage on L1 (frontiers + > known): " + r5a);
        float pExpMage = r5a.probs[NavSkill.EXPLORE.ordinal()];
        float pDownEarlyMage = r5a.probs[NavSkill.GOTO_DOWN_STAIRS.ordinal()];
        check(tally, String.format("clvl 1 High-Elf Mage on L1 prefers EXPLORE (%.3f) > DOWN (%.3f)",
                pExpMage, pDownEarlyMage), pExpMage > pDownEarlyMage);

        // 5b reuses prepWarrior on explored L1 (no frontiers, < and > known)
        System.out.println("5b. Stocked clvl 6 Warrior on explored L1 (< and > known): " + r1b);
        check(tally, "Stocked clvl 6 Warrior on explored L1 -> GOTO_DOWN_STAIRS",
                r1b.best == NavSkill.GOTO_DOWN_STAIRS);

        // Probe 6: Breeder outbreak on a fresh floor (turnsOnFloor=120, exploredTiles=80,
        // clvl 4, maxBreedersOnFloor=5). The anti-munchkin guard must NOT mask '<' (retreat
        // is legal), and the trained model must pick GOTO_UP_STAIRS end-to-end through
        // effectiveLegalMask + the 118/119 breeder features.
        ProbeCase breederOutbreak = buildDungeonProbe(
                CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                1, 1, 4, 45, 45, 0, 0, 200, 8000, 80, 120,
                new String[] {"a) 3 Rations of Food   2.4 lb"},
                new String[] {
                        "a) Wielding      a Long Sword (2d5) (+2,+2)",
                        "f) Light source  a Wooden Torch (4000 turns)"
                },
                5,
                "################",
                "#<.....@..>...  ",
                "################");
        boolean[] effBreederMask = LearnedNavPlanner.effectiveLegalMask(breederOutbreak.ctx);
        ProbeResult r6 = scoreProbe(eval, new ProbeCase(breederOutbreak.ctx, effBreederMask));
        System.out.println("6. Breeder outbreak clvl 4 on fresh L1 (maxBreeders=5, turns=120, tiles=80) "
                + "effMask=" + r6);
        if (eval.policy().featDim() >= SkillFeatureEncoder.FEAT_DIM) {
            // Matching breeder-free control (identical except maxBreedersOnFloor=0),
            // scored with the same effBreederMask so any P(GOTO_UP_STAIRS) shift is
            // attributable solely to the 118/119 breeder features, not to masking.
            ProbeCase breederControl = buildDungeonProbe(
                    CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                    1, 1, 4, 45, 45, 0, 0, 200, 8000, 80, 120,
                    new String[] {"a) 3 Rations of Food   2.4 lb"},
                    new String[] {
                            "a) Wielding      a Long Sword (2d5) (+2,+2)",
                            "f) Light source  a Wooden Torch (4000 turns)"
                    },
                    0,
                    "################",
                    "#<.....@..>...  ",
                    "################");
            ProbeResult r6Control = scoreProbe(eval, new ProbeCase(breederControl.ctx, effBreederMask));
            System.out.println("6-control. Breeder-free clvl 4 on fresh L1 (maxBreeders=0, turns=120, tiles=80) "
                    + "effMask=" + r6Control
                    + String.format(Locale.ROOT,
                            " | P(GOTO_UP_STAIRS)=%.3f (breeder: %.3f)",
                            r6Control.probs[NavSkill.GOTO_UP_STAIRS.ordinal()],
                            r6.probs[NavSkill.GOTO_UP_STAIRS.ordinal()]));
        }
        check(tally, "Breeder outbreak (effMask keeps '<' legal) -> GOTO_UP_STAIRS",
                effBreederMask[NavSkill.GOTO_UP_STAIRS.ordinal()]
                        && r6.best == NavSkill.GOTO_UP_STAIRS);

        System.out.printf("Sanity probes: %d/%d PASS%n", tally[0], tally[1]);
        return tally;
    }

    private record ProbeCase(NavContext ctx, boolean[] mask) {}

    private record ProbeResult(NavSkill best, float[] probs) {
        @Override
        public String toString() {
            // Print top-3 legal skills with probabilities
            Integer[] idx = new Integer[NavSkill.NUM_SKILLS];
            for (int i = 0; i < idx.length; i++) idx[i] = i;
            Arrays.sort(idx, (a, b) -> Float.compare(probs[b], probs[a]));
            StringBuilder sb = new StringBuilder();
            sb.append(best.name()).append(" [");
            int shown = 0;
            for (int i : idx) {
                if (probs[i] <= 0.001f || shown >= 3) break;
                if (shown++ > 0) sb.append(", ");
                sb.append(String.format(Locale.ROOT, "%s=%.1f%%", NavSkill.values()[i].name(), probs[i] * 100f));
            }
            sb.append(']');
            return sb.toString();
        }
    }

    private static ProbeResult scoreProbe(SkillEvaluator eval, ProbeCase pc) {
        SkillFeatureEncoder.EncodedInput enc = SkillFeatureEncoder.encode(pc.ctx, pc.mask);
        float[] probs = eval.predictProbs(enc.feats(), enc.raceId(), enc.classId(), pc.mask);
        int best = -1;
        float bestP = -1f;
        for (int i = 1; i < NavSkill.NUM_SKILLS; i++) {
            if (pc.mask[i] && probs[i] > bestP) {
                bestP = probs[i];
                best = i;
            }
        }
        return new ProbeResult(best >= 0 ? NavSkill.values()[best] : NavSkill.TACTICAL, probs);
    }

    private static ProbeCase buildDungeonProbe(int race, int cls, int depth, int maxDepth, int clvl,
            int chp, int mhp, int csp, int msp, int au, int food, int exploredTiles, int turnsOnFloor,
            String[] invenRows, String[] equipRows, String... mapLines) {
        return buildDungeonProbe(race, cls, depth, maxDepth, clvl, chp, mhp, csp, msp, au, food,
                exploredTiles, turnsOnFloor, invenRows, equipRows, 0, mapLines);
    }

    private static ProbeCase buildDungeonProbe(int race, int cls, int depth, int maxDepth, int clvl,
            int chp, int mhp, int csp, int msp, int au, int food, int exploredTiles, int turnsOnFloor,
            String[] invenRows, String[] equipRows, int maxBreedersOnFloor, String... mapLines) {
        Snapshot sc = makeProbeSnap(race, cls, depth, maxDepth, clvl, chp, mhp, csp, msp, au, food,
                500, invenRows, equipRows, mapLines);
        FloorMemory floor = new FloorMemory();
        floor.update(sc, new PanelOffset(true, 10, 10));
        FloorSummary rawSum = floor.summary(true);
        FloorSummary sum = new FloorSummary(
                rawSum.depth(), Math.max(rawSum.exploredTiles(), exploredTiles),
                rawSum.frontierTiles(), rawSum.distNearestFrontier(),
                rawSum.knownUpStairs(), rawSum.distUpStairs(),
                rawSum.knownDownStairs(), rawSum.distDownStairs(),
                rawSum.reachableLoot(), rawSum.distNearestLoot(),
                rawSum.visibleMonsters(), rawSum.currentTileVisits(),
                Math.max(rawSum.turnsOnFloor(), turnsOnFloor),
                rawSum.knownShopsMask(), rawSum.chartEpoch(), rawSum.exactCoords(),
                Math.max(rawSum.maxBreedersOnFloor(), maxBreedersOnFloor));
        PackInfo pack = PackInfo.fromSnapshot(sc);
        boolean restElig = NavExecutor.isRestEligible(sc, pack);
        NavStep expStep = floor.routeToExplore(true);
        NavStep downStep = floor.routeToDownStairs(true);
        NavStep upStep = floor.routeToUpStairs(true);
        NavStep lootStep = floor.routeToNearestLoot();
        boolean[] legal = new boolean[NavSkill.NUM_SKILLS];
        legal[NavSkill.EXPLORE.ordinal()] = expStep.isFound();
        legal[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = downStep.isFound();
        legal[NavSkill.GOTO_UP_STAIRS.ordinal()] = upStep.isFound();
        legal[NavSkill.STAGE_AT_UP_STAIRS.ordinal()] = upStep.isFound() && upStep.kind() != NavStep.ActionKind.ASCEND;
        legal[NavSkill.FETCH_LOOT.ordinal()] = lootStep.isFound();
        legal[NavSkill.SAFE_REST.ordinal()] = restElig;
        NavContext ctx = new NavContext(sc, floor, sum, new TownMemory(), GearCatalog.parseCharContext(sc),
                pack, legal, 50, 0, 0, false, true, false, 0, 0, 0, restElig, false,
                lootStep.isFound() ? lootStep.distance() : -1);
        return new ProbeCase(ctx, legal);
    }

    private static ProbeCase buildTownProbe(int race, int cls, int clvl, int maxDepth,
            int chp, int mhp, int au, int food, int visitedMask, int townActions,
            String[] invenRows, String[] equipRows, boolean applyVisitedMaskToLegal) {
        String[] townMap = {
                "################",
                "#1.2.3.4.5.6.7.#",
                "#......@......>#",
                "################"
        };
        Snapshot sc = makeProbeSnap(race, cls, 0, maxDepth, clvl, chp, mhp, 0, 0, au, food,
                100, invenRows, equipRows, townMap);
        FloorMemory floor = new FloorMemory();
        floor.update(sc, new PanelOffset(true, 0, 0));
        FloorSummary rawSum = floor.summary(true);
        FloorSummary sum = new FloorSummary(
                0, Math.max(rawSum.exploredTiles(), 1400),
                rawSum.frontierTiles(), rawSum.distNearestFrontier(),
                rawSum.knownUpStairs(), rawSum.distUpStairs(),
                rawSum.knownDownStairs(), rawSum.distDownStairs(),
                rawSum.reachableLoot(), rawSum.distNearestLoot(),
                rawSum.visibleMonsters(), rawSum.currentTileVisits(),
                townActions * 10,
                rawSum.knownShopsMask(), rawSum.chartEpoch(), rawSum.exactCoords(),
                rawSum.maxBreedersOnFloor());
        PackInfo pack = PackInfo.fromSnapshot(sc);
        boolean[] legal = new boolean[NavSkill.NUM_SKILLS];
        legal[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = floor.routeToDownStairs(true).isFound();
        for (int st = 0; st < StoreScreen.NUM_STORES; st++) {
            boolean vis = ((visitedMask >>> st) & 1) != 0;
            legal[NavSkill.townShop(st).ordinal()] = (!applyVisitedMaskToLegal || !vis)
                    && floor.routeToTownStore(st, true).isFound();
        }
        NavContext ctx = new NavContext(sc, floor, sum, new TownMemory(), GearCatalog.parseCharContext(sc),
                pack, legal, townActions, townActions, 0, false, true, false, visitedMask, 0, 0,
                false, false, -1);
        return new ProbeCase(ctx, legal);
    }

    private static Snapshot makeProbeSnap(int race, int cls, int depth, int maxDepth, int clvl,
            int chp, int mhp, int csp, int msp, int au, int food, int turn,
            String[] invenRows, String[] equipRows, String... mapLines) {
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = depth;
        stats[Snapshot.MAX_DEPTH] = maxDepth;
        stats[Snapshot.LEV] = clvl;
        stats[Snapshot.MAX_LEV] = clvl;
        stats[Snapshot.EXP] = clvl * clvl * 25;
        stats[Snapshot.MAX_EXP] = stats[Snapshot.EXP];
        stats[Snapshot.CHP] = chp;
        stats[Snapshot.MHP] = mhp;
        stats[Snapshot.CSP] = csp;
        stats[Snapshot.MSP] = msp;
        stats[Snapshot.AU] = au;
        stats[Snapshot.TURN] = turn;
        stats[Snapshot.FOOD] = food;
        stats[Snapshot.RACE] = race;
        stats[Snapshot.CLASS] = cls;

        char[] chars = new char[Snapshot.CELLS];
        byte[] attrs = new byte[Snapshot.CELLS];
        char[] pchars = new char[Snapshot.PANELS * Snapshot.CELLS];
        byte[] pattrs = new byte[Snapshot.PANELS * Snapshot.CELLS];
        Arrays.fill(chars, ' ');
        Arrays.fill(attrs, (byte) 1);
        Arrays.fill(pchars, ' ');
        Arrays.fill(pattrs, (byte) 1);

        putRow(chars, 1, "Human       ");
        putRow(chars, 3, "Adventurer  ");
        putRow(chars, 4, String.format("LEVEL     %2d", clvl));
        if (food < 2000) {
            putRow(chars, Snapshot.ROWS - 1, "Hungry                                        200 ft");
        }
        putPanelRow(pchars, Snapshot.MONLIST, 0, "You can see no monsters.");
        for (int i = 0; i < invenRows.length; i++) {
            putPanelRow(pchars, Snapshot.INVEN, i + 1, invenRows[i]);
        }
        for (String eq : equipRows) {
            if (eq.length() < 2) continue;
            char letter = eq.charAt(0);
            int row = switch (letter) {
                case 'a' -> 0; case 'b' -> 1; case 'c' -> 2; case 'd' -> 3;
                case 'e' -> 4; case 'f' -> 5; case 'g' -> 6; case 'i' -> 7;
                case 'm' -> 8; case 'n' -> 9; case 'o' -> 10; case 'p' -> 11;
                default -> -1;
            };
            if (row >= 0) putPanelRow(pchars, Snapshot.EQUIP, row, eq);
        }

        int cx = 0, cy = 0;
        for (int vy = 0; vy < mapLines.length; vy++) {
            String line = mapLines[vy];
            for (int vx = 0; vx < line.length(); vx++) {
                char c = line.charAt(vx);
                int sx = FloorMemory.COL_MAP + vx;
                int sy = FloorMemory.ROW_MAP + vy;
                chars[sy * Snapshot.COLS + sx] = c;
                if (c == '@') {
                    cx = sx;
                    cy = sy;
                }
            }
        }

        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int s : stats) b.putInt(s);
        b.putShort((short) cx);
        b.putShort((short) cy);
        for (char c : chars) b.putChar(c);
        b.put(attrs);
        for (char c : pchars) b.putChar(c);
        b.put(pattrs);
        b.flip();
        return Snapshot.read(b);
    }

    private static void putRow(char[] chars, int y, String s) {
        for (int x = 0; x < Snapshot.COLS && x < s.length(); x++) {
            chars[y * Snapshot.COLS + x] = s.charAt(x);
        }
    }

    private static void putPanelRow(char[] pchars, int panel, int y, String s) {
        int base = panel * Snapshot.CELLS + y * Snapshot.COLS;
        for (int x = 0; x < Snapshot.COLS && x < s.length(); x++) {
            pchars[base + x] = s.charAt(x);
        }
    }

    private static void check(int[] tally, String label, boolean ok) {
        tally[1]++;
        if (ok) tally[0]++;
        System.out.printf("  [%s] %s%n", ok ? "PASS" : "FAIL", label);
    }

    private static void shuffle(int[] a, Random rng) {
        for (int i = a.length - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int t = a[i];
            a[i] = a[j];
            a[j] = t;
        }
    }
}
