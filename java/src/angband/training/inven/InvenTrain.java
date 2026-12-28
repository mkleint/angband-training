package angband.training.inven;

import angband.training.MpsAutoreleasePool;
import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearProps;
import angband.training.inven.InvenCatalog.EquipSummary;
import angband.training.inven.InvenCatalog.InvenItem;
import angband.training.inven.InvenFeatureEncoder.PackState;
import angband.training.inven.InvenFeatureEncoder.PackSummary;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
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
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Trains {@link InvenScorer} with weighted pairwise Bradley-Terry loss on extracted
 * {@code .ipair.gz} datasets ({@link InvenPairExtractor}), evaluates per-source and per-category
 * accuracy on held-out validation traces, and runs comprehensive qualitative equilibrium probes.
 *
 * <p>Usage: InvenTrain [options] --data DIR
 */
public final class InvenTrain {

    /**
     * Per-source weights balancing positive marginal, negative marginal, saturation cliffs,
     * and direct pairwise ranking so the EMPTY = 0.0 boundary has no global class-prior bias.
     */
    private static final float[] SOURCE_WEIGHTS = {
            1.0f, // dungeon_drop (EMPTY > dropped)
            1.2f, // pack_rank (kept > dropped)
            2.5f, // floor_swap (picked > dropped)
            1.5f, // dungeon_pickup (picked > EMPTY)
            2.0f, // store_buy (bought > EMPTY)
            1.2f, // store_leave_sat (EMPTY > remaining_ware at town exit)
            1.0f  // store_sell (EMPTY > sold)
    };

    private static void usage() {
        System.err.println("""
                usage: InvenTrain [options]
                  --data DIR         directory containing train.ipair.gz and val.ipair.gz (default runs/inven-data)
                  --out DIR          output directory (default runs/inven-<timestamp>)
                  --device mps|cpu   (default mps)
                  --epochs N         training epochs (default 20)
                  --batch B          minibatch size (default 512)
                  --lr X             initial Adam learning rate (default 1e-3)
                  --seed S           (default 1)
                  --probe-only PATH  skip training and run qualitative probe on existing checkpoint
                """);
        System.exit(2);
    }

    private record ParsedPair(int source, float weight, int primaryCat,
            InvenItem winner, InvenItem loser, PackState state) {}

    public static void main(String[] args) throws Exception {
        Path dataDir = Path.of("runs/inven-data");
        Path out = null;
        Path probeOnly = null;
        String device = "mps";
        int epochs = 20, batch = 512;
        float lr = 1e-3f;
        long seed = 1;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--data" -> dataDir = Path.of(args[++i]);
                case "--out" -> out = Path.of(args[++i]);
                case "--device" -> device = args[++i];
                case "--epochs" -> epochs = Integer.parseInt(args[++i]);
                case "--batch" -> batch = Integer.parseInt(args[++i]);
                case "--lr" -> lr = Float.parseFloat(args[++i]);
                case "--seed" -> seed = Long.parseLong(args[++i]);
                case "--probe-only" -> probeOnly = Path.of(args[++i]);
                case "-h", "--help" -> usage();
                default -> usage();
            }
        }

        Device dev = "mps".equals(device) ? Device.of("mps", 0) : Device.fromName(device);

        if (probeOnly != null) {
            try (InvenEvaluator eval = InvenEvaluator.load(probeOnly, dev)) {
                runSanityProbe(eval);
            }
            return;
        }

        if (out == null) {
            out = Path.of("runs", "inven-" + LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss")));
        }
        Files.createDirectories(out);
        Files.writeString(out.resolve("run.txt"), "args: " + String.join(" ", args) + "\n");

        System.out.println("loading pairs from " + dataDir + "...");
        long loadT0 = System.nanoTime();
        List<ParsedPair> train = loadParsed(dataDir.resolve("train.ipair.gz"));
        List<ParsedPair> val = loadParsed(dataDir.resolve("val.ipair.gz"));
        System.out.printf("loaded %,d train pairs, %,d val pairs in %.1fs%n",
                train.size(), val.size(), (System.nanoTime() - loadT0) / 1e9);

        long totalSteps = (long) epochs * ((train.size() + batch - 1) / batch);
        Tracker lrTracker = Tracker.cosine()
                .setBaseValue(lr)
                .optFinalValue(lr * 0.05f)
                .setMaxUpdates((int) Math.max(1, totalSteps))
                .build();

        try (Model model = Model.newInstance("inven", dev)) {
            InvenScorer scorer = new InvenScorer();
            model.setBlock(scorer);
            DefaultTrainingConfig cfg = new DefaultTrainingConfig(Loss.l2Loss())
                    .optDevices(new Device[] {dev})
                    .optOptimizer(Optimizer.adam().optLearningRateTracker(lrTracker).optClipGrad(1.0f).build());

            try (Trainer trainer = model.newTrainer(cfg);
                 PrintWriter csv = new PrintWriter(Files.newBufferedWriter(out.resolve("metrics.csv")))) {
                trainer.initialize(
                        new Shape(1, InvenFeatureEncoder.ITEM_DIM),
                        new Shape(1),
                        new Shape(1, InvenFeatureEncoder.MARGINAL_DIM),
                        new Shape(1, InvenFeatureEncoder.MAX_PACK, InvenFeatureEncoder.ITEM_DIM),
                        new Shape(1, InvenFeatureEncoder.MAX_PACK),
                        new Shape(1, InvenFeatureEncoder.PACK_AGG_DIM),
                        new Shape(1, InvenFeatureEncoder.CHAR_DIM),
                        new Shape(1),
                        new Shape(1));

                long params = 0;
                for (Pair<String, Parameter> p : scorer.getParameters()) params += p.getValue().getArray().size();
                System.out.printf("InvenScorer: %,d parameters on %s, %d epochs, batch %d, lr %.1e%n",
                        params, dev, epochs, batch, lr);

                csv.println("epoch,train_loss,train_acc,val_loss,val_acc,val_macro,val_drop,val_swap,val_pickup,val_buy,val_sat,val_sell,seconds");
                ParameterStore ps = new ParameterStore(trainer.getManager(), false);
                Random rng = new Random(seed);
                int[] perm = new int[train.size()];
                for (int i = 0; i < perm.length; i++) perm[i] = i;

                double bestMacro = -1.0;
                long t0 = System.nanoTime();
                for (int ep = 1; ep <= epochs; ep++) {
                    shuffle(perm, rng);
                    double trLossSum = 0;
                    long trCorrect = 0, trCount = 0;
                    for (int off = 0; off < perm.length; off += batch) {
                        int n = Math.min(batch, perm.length - off);
                        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
                             NDManager sub = trainer.getManager().newSubManager(dev);
                             GradientCollector gc = trainer.newGradientCollector()) {
                            BatchData bd = buildBatch(train, perm, off, n, sub);
                            NDArray ctx = scorer.encodeContext(ps, bd.packFeats, bd.packIds, bd.packAgg,
                                    bd.charFeats, bd.race, bd.cls, true);
                            NDArray sw = scorer.scoreCandidates(ps, bd.winFeats, bd.winId, bd.winMarg, ctx, true);
                            NDArray sl = scorer.scoreCandidates(ps, bd.loseFeats, bd.loseId, bd.loseMarg, ctx, true);
                            NDArray diff = sw.sub(sl);
                            // Numerically stable softplus(-diff) = relu(-diff) + log(1 + exp(-|diff|))
                            NDArray neg = diff.neg();
                            NDArray sp = neg.maximum(0f).add(diff.abs().neg().exp().add(1f).log());
                            NDArray pairLoss = sp.mul(bd.weights).sum().div(bd.weights.sum());
                            NDArray reg = sw.square().add(sl.square()).mean().mul(1e-4f);
                            NDArray loss = pairLoss.add(reg);
                            gc.backward(loss);
                            trainer.step();

                            trLossSum += pairLoss.getFloat() * n;
                            trCorrect += diff.gt(0f).toType(DataType.INT64, false).sum().getLong();
                            trCount += n;
                        }
                    }

                    EvalResult ev = evaluate(val, batch, scorer, ps, trainer.getManager(), dev);
                    double sec = (System.nanoTime() - t0) / 1e9;
                    double trLoss = trLossSum / Math.max(1, trCount);
                    double trAcc = 100.0 * trCorrect / Math.max(1, trCount);
                    double macro = ev.macroSourceAcc();
                    System.out.printf("ep %2d/%d  tr_loss %.4f acc %.2f%% | val_loss %.4f acc %.2f%% macro %.2f%%  "
                                    + "drop %.1f%% swap %.1f%% pick %.1f%% buy %.1f%% sat %.1f%% sell %.1f%%  (%.1fs)%n",
                            ep, epochs, trLoss, trAcc, ev.loss, ev.acc(), macro,
                            ev.srcAcc(InvenPairExtractor.SRC_DUNGEON_DROP),
                            ev.srcAcc(InvenPairExtractor.SRC_FLOOR_SWAP),
                            ev.srcAcc(InvenPairExtractor.SRC_DUNGEON_PICKUP),
                            ev.srcAcc(InvenPairExtractor.SRC_STORE_BUY),
                            ev.srcAcc(InvenPairExtractor.SRC_STORE_LEAVE_SAT),
                            ev.srcAcc(InvenPairExtractor.SRC_STORE_SELL), sec);
                    csv.printf("%d,%.5f,%.3f,%.5f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.1f%n",
                            ep, trLoss, trAcc, ev.loss, ev.acc(), macro,
                            ev.srcAcc(InvenPairExtractor.SRC_DUNGEON_DROP),
                            ev.srcAcc(InvenPairExtractor.SRC_FLOOR_SWAP),
                            ev.srcAcc(InvenPairExtractor.SRC_DUNGEON_PICKUP),
                            ev.srcAcc(InvenPairExtractor.SRC_STORE_BUY),
                            ev.srcAcc(InvenPairExtractor.SRC_STORE_LEAVE_SAT),
                            ev.srcAcc(InvenPairExtractor.SRC_STORE_SELL), sec);
                    csv.flush();

                    if (macro >= bestMacro) {
                        bestMacro = macro;
                        model.setProperty("Epoch", String.valueOf(ep));
                        model.save(out, "inven");
                    }
                    if (ep == epochs) {
                        System.out.println("\n=== Validation breakdown (final epoch) ===");
                        ev.printReport();
                    }
                }
            }

            // Run qualitative equilibrium probe on best saved checkpoint
            System.out.println("\n=== Qualitative Equilibrium Probe (best checkpoint) ===");
            try (InvenEvaluator eval = InvenEvaluator.load(out, dev)) {
                runSanityProbe(eval);
            }
        }
    }

    private static List<ParsedPair> loadParsed(Path file) throws IOException {
        InvenCatalog ic = InvenCatalog.get();
        List<ParsedPair> out = new ArrayList<>();
        InvenPairExtractor.forEachPair(file, p -> {
            InvenItem w = p.winnerRaw().isEmpty() ? InvenItem.EMPTY : ic.parse(p.winnerRaw());
            InvenItem l = p.loserRaw().isEmpty() ? InvenItem.EMPTY : ic.parse(p.loserRaw());
            if (!w.present && !l.present) return;
            List<InvenItem> pack = new ArrayList<>(p.packRaw().length);
            for (String r : p.packRaw()) {
                InvenItem it = ic.parse(r);
                if (it.present) pack.add(it);
            }
            PackState state = new PackState(p.ctx(), p.equip(), pack,
                    p.quiverArrows(), p.quiverBolts(), p.quiverShots(), p.quiverSlotsUsed(),
                    p.spellCapMask(), p.statusMask());
            int cat = (w.present ? w : l).def.category();
            float wt = p.source() >= 0 && p.source() < SOURCE_WEIGHTS.length ? SOURCE_WEIGHTS[p.source()] : 1.0f;
            out.add(new ParsedPair(p.source(), wt, cat, w, l, state));
        });
        return out;
    }

    private record BatchData(NDArray winFeats, NDArray winId, NDArray winMarg,
            NDArray loseFeats, NDArray loseId, NDArray loseMarg,
            NDArray packFeats, NDArray packIds, NDArray packAgg, NDArray charFeats,
            NDArray race, NDArray cls, NDArray weights) {}

    private static BatchData buildBatch(List<ParsedPair> data, int[] perm, int off, int n, NDManager m) {
        int ID = InvenFeatureEncoder.ITEM_DIM;
        int MD = InvenFeatureEncoder.MARGINAL_DIM;
        int AD = InvenFeatureEncoder.PACK_AGG_DIM;
        int CD = InvenFeatureEncoder.CHAR_DIM;
        int P = InvenFeatureEncoder.MAX_PACK;

        float[] winF = new float[n * ID], loseF = new float[n * ID];
        long[] winId = new long[n], loseId = new long[n];
        float[] winM = new float[n * MD], loseM = new float[n * MD];
        float[] packF = new float[n * P * ID];
        long[] packId = new long[n * P];
        float[] packA = new float[n * AD];
        float[] charF = new float[n * CD];
        long[] race = new long[n], cls = new long[n];
        float[] weights = new float[n];
        PackSummary sum = new PackSummary();

        for (int i = 0; i < n; i++) {
            ParsedPair p = data.get(perm != null ? perm[off + i] : off + i);
            PackState st = p.state;
            InvenFeatureEncoder.encodePackSlots(st, packF, i * P * ID, packId, i * P);
            InvenFeatureEncoder.encodePackAgg(st, packA, i * AD, sum);
            InvenFeatureEncoder.encodeItem(p.winner, true, winF, i * ID);
            winId[i] = InvenFeatureEncoder.encodeItemId(p.winner);
            InvenFeatureEncoder.encodeMarginal(p.winner, sum, winM, i * MD);
            InvenFeatureEncoder.encodeItem(p.loser, true, loseF, i * ID);
            loseId[i] = InvenFeatureEncoder.encodeItemId(p.loser);
            InvenFeatureEncoder.encodeMarginal(p.loser, sum, loseM, i * MD);
            InvenFeatureEncoder.encodeChar(st, charF, i * CD);
            race[i] = InvenFeatureEncoder.clampRace(st.ctx.race());
            cls[i] = InvenFeatureEncoder.clampClass(st.ctx.cls());
            weights[i] = p.weight;
        }

        return new BatchData(
                m.create(winF, new Shape(n, ID)), m.create(winId, new Shape(n)), m.create(winM, new Shape(n, MD)),
                m.create(loseF, new Shape(n, ID)), m.create(loseId, new Shape(n)), m.create(loseM, new Shape(n, MD)),
                m.create(packF, new Shape(n, P, ID)), m.create(packId, new Shape(n, P)),
                m.create(packA, new Shape(n, AD)), m.create(charF, new Shape(n, CD)),
                m.create(race, new Shape(n)), m.create(cls, new Shape(n)), m.create(weights, new Shape(n)));
    }

    private static final class EvalResult {
        double loss;
        long total, correct;
        long[] srcTot = new long[InvenPairExtractor.NUM_SOURCES];
        long[] srcCor = new long[InvenPairExtractor.NUM_SOURCES];
        long[] catTot = new long[InvenProps.NUM_CATS];
        long[] catCor = new long[InvenProps.NUM_CATS];

        double acc() { return 100.0 * correct / Math.max(1, total); }
        double srcAcc(int s) { return srcTot[s] > 0 ? 100.0 * srcCor[s] / srcTot[s] : 0.0; }

        double macroSourceAcc() {
            double sum = 0.0;
            int cnt = 0;
            for (int s = 0; s < InvenPairExtractor.NUM_SOURCES; s++) {
                if (srcTot[s] > 0) {
                    sum += srcAcc(s);
                    cnt++;
                }
            }
            return cnt > 0 ? sum / cnt : 0.0;
        }

        void printReport() {
            System.out.printf("Overall: %.2f%% (%,d / %,d), macro-source %.2f%%, loss %.4f%n",
                    acc(), correct, total, macroSourceAcc(), loss);
            System.out.println("By source:");
            for (int s = 0; s < InvenPairExtractor.NUM_SOURCES; s++) {
                if (srcTot[s] > 0) {
                    System.out.printf("  %-16s  %6.2f%%  (%,d / %,d)%n",
                            InvenPairExtractor.SOURCE_NAMES[s], srcAcc(s), srcCor[s], srcTot[s]);
                }
            }
            System.out.println("By item category:");
            for (int c = 0; c < InvenProps.NUM_CATS; c++) {
                if (catTot[c] > 0) {
                    System.out.printf("  %-12s  %6.2f%%  (%,d / %,d)%n",
                            InvenProps.CAT_NAMES[c], 100.0 * catCor[c] / catTot[c], catCor[c], catTot[c]);
                }
            }
        }
    }

    private static EvalResult evaluate(List<ParsedPair> val, int batch, InvenScorer scorer,
            ParameterStore ps, NDManager root, Device dev) {
        EvalResult ev = new EvalResult();
        double lossSum = 0;
        for (int off = 0; off < val.size(); off += batch) {
            int n = Math.min(batch, val.size() - off);
            try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
                 NDManager sub = root.newSubManager(dev)) {
                BatchData bd = buildBatch(val, null, off, n, sub);
                NDArray ctx = scorer.encodeContext(ps, bd.packFeats, bd.packIds, bd.packAgg,
                        bd.charFeats, bd.race, bd.cls, false);
                NDArray sw = scorer.scoreCandidates(ps, bd.winFeats, bd.winId, bd.winMarg, ctx, false);
                NDArray sl = scorer.scoreCandidates(ps, bd.loseFeats, bd.loseId, bd.loseMarg, ctx, false);
                NDArray diff = sw.sub(sl);
                NDArray sp = diff.neg().maximum(0f).add(diff.abs().neg().exp().add(1f).log());
                lossSum += sp.mean().getFloat() * n;
                float[] diffs = diff.toFloatArray();
                for (int i = 0; i < n; i++) {
                    ParsedPair p = val.get(off + i);
                    boolean ok = diffs[i] > 0f;
                    ev.total++;
                    if (ok) ev.correct++;
                    ev.srcTot[p.source]++;
                    if (ok) ev.srcCor[p.source]++;
                    if (p.primaryCat >= 0 && p.primaryCat < InvenProps.NUM_CATS) {
                        ev.catTot[p.primaryCat]++;
                        if (ok) ev.catCor[p.primaryCat]++;
                    }
                }
            }
        }
        ev.loss = lossSum / Math.max(1, ev.total);
        return ev;
    }

    // --- Comprehensive Qualitative Equilibrium Probes ---

    public static void runSanityProbe(InvenEvaluator eval) {
        GearCatalog gc = GearCatalog.get();
        InvenCatalog ic = InvenCatalog.get();

        GearItem[] torchKit = baseKit(gc, "a Wooden Torch (4500 turns)   2.2 lb", null, null);
        GearItem[] phialKit = baseKit(gc, "the Phial of Galadriel   1.0 lb", null, null);
        GearItem[] rPoisKit = baseKit(gc, "a Lantern (7500 turns)   5.0 lb", "a Ring of Resist Poison   0.2 lb", null);
        GearItem[] bowKit = baseKit(gc, "a Wooden Torch (4500 turns)   2.2 lb", null, "a Short Bow (x2) (+4,+4)   3.0 lb");

        // 1. Depth & Max-HP Heal Scaling
        CharContext w3 = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                3, 3, 3, 38, 0, 200, false, 17f, 10f, 10f, 15f, 16f, true, 40f);
        PackState pEarly = makeState(w3, torchKit, List.of(
                "10 Rations of Food   8.0 lb",
                "10 Wooden Torches (4500 turns)   22.0 lb",
                "5 Scrolls of Phase Door   2.5 lb"), 0);
        float[] sEarly = probeScores(eval, "1a. Early Warrior (clvl 3, maxDepth 3, MHP 38, 0 heals)", pEarly, List.of(
                "a Potion of Cure Light Wounds   0.4 lb",
                "a Potion of Cure Serious Wounds   0.4 lb",
                "a Potion of Cure Critical Wounds   0.4 lb",
                "(nothing)"));
        check("Early CLW > 0", sEarly[0] > 0f);
        check("EMPTY == 0.0", sEarly[3] == 0.0f);

        CharContext w12 = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                12, 12, 12, 140, 0, 1500, false, 18f, 10f, 10f, 16f, 17f, true, 50f);
        PackState pEarlyMid = makeState(w12, torchKit, List.of(
                "10 Rations of Food   8.0 lb",
                "10 Wooden Torches (4500 turns)   22.0 lb",
                "5 Scrolls of Phase Door   2.5 lb"), 0);
        float[] sEarlyMid = probeScores(eval, "1b. Early-Mid Warrior (clvl 12, maxDepth 12, MHP 140, 0 heals)", pEarlyMid, List.of(
                "a Potion of Cure Light Wounds   0.4 lb",
                "a Potion of Cure Serious Wounds   0.4 lb",
                "a Potion of Cure Critical Wounds   0.4 lb"));
        check("clvl 12 CCW > CLW > 0", sEarlyMid[2] > sEarlyMid[0] && sEarlyMid[2] > 0f);

        CharContext w25 = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                25, 25, 25, 320, 0, 15000, false, 20f, 12f, 12f, 18f, 19f, true, 90f);
        PackState pMid = makeState(w25, phialKit, List.of(
                "5 Rations of Food   4.0 lb",
                "6 Potions of Cure Critical Wounds   2.4 lb",
                "2 Potions of Healing   0.8 lb",
                "5 Scrolls of Phase Door   2.5 lb",
                "3 Scrolls of Teleportation   1.5 lb"), 0);
        float[] sMid = probeScores(eval, "1c. Mid Warrior (clvl 25, maxDepth 25, MHP 320, 6 CCW + 2 !Healing)", pMid, List.of(
                "a Potion of Cure Light Wounds   0.4 lb",
                "a Potion of Cure Serious Wounds   0.4 lb",
                "a Potion of Cure Critical Wounds   0.4 lb",
                "a Potion of Healing   0.4 lb"));
        check("Mid !Healing > CCW > 0", sMid[3] > sMid[2] && sMid[2] > 0f);
        check("Mid CLW < 0 (obsolete)", sMid[0] < 0f);
        check("Mid CSW < 0 (obsolete)", sMid[1] < 0f);

        CharContext w45 = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                45, 65, 65, 850, 0, 100000, false, 30f, 16f, 16f, 26f, 30f, true, 120f);
        PackState pDeep = makeState(w45, phialKit, List.of(
                "5 Pieces of Elvish Waybread   1.5 lb",
                "10 Potions of Healing   4.0 lb",
                "2 Rods of Healing   3.0 lb",
                "10 Potions of Cure Critical Wounds   4.0 lb",
                "5 Scrolls of Teleportation   2.5 lb"), 0);
        float[] sDeep = probeScores(eval, "1d. Deep Warrior (clvl 45, maxDepth 65, MHP 850, 10 !Healing + 2 Rods of Healing)", pDeep, List.of(
                "a Potion of Cure Light Wounds   0.4 lb",
                "a Potion of Cure Serious Wounds   0.4 lb",
                "a Potion of *Healing*   0.4 lb",
                "a Potion of Life   0.4 lb"));
        check("Deep *Healing* > 0", sDeep[2] > 0f);
        check("Deep !Life > 0", sDeep[3] > 0f);
        check("Deep CLW < 0", sDeep[0] < 0f);
        check("Deep CSW < 0", sDeep[1] < 0f);

        // 2. Cross-item & Equipment/Spell Substitution ("5 Rods of Curing -> Neutralize Poison obsolete")
        CharContext w18 = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                18, 18, 18, 220, 0, 5000, false, 18.5f, 11f, 11f, 17f, 18f, true, 75f);
        PackState pNoCure = makeState(w18, phialKit, List.of(
                "10 Rations of Food   8.0 lb",
                "10 Scrolls of Phase Door   5.0 lb",
                "5 Scrolls of Word of Recall   2.5 lb",
                "3 Scrolls of Teleportation   1.5 lb"), 0);
        float[] sNoCure = probeScores(eval, "2a. Warrior clvl 18 (no rPois, 0 cures)", pNoCure, List.of(
                "a Potion of Neutralize Poison   0.4 lb",
                "a Potion of Cure Critical Wounds   0.4 lb",
                "a Potion of Healing   0.4 lb"));
        check("No-cure Neutralize Poison > 0", sNoCure[0] > 0f);
        check("No-cure CCW & !Healing >> Neutralize Poison", sNoCure[1] > sNoCure[0] && sNoCure[2] > sNoCure[0]);

        PackState p5Rods = makeState(w18, phialKit, List.of(
                "10 Rations of Food   8.0 lb",
                "10 Scrolls of Phase Door   5.0 lb",
                "5 Scrolls of Word of Recall   2.5 lb",
                "3 Scrolls of Teleportation   1.5 lb",
                "5 Rods of Curing   7.5 lb"), 0);
        float[] s5Rods = probeScores(eval, "2b. Warrior clvl 18 (holding 5 Rods of Curing)", p5Rods, List.of(
                "a Potion of Neutralize Poison   0.4 lb",
                "a Potion of Healing   0.4 lb"));
        check("5 Rods of Curing -> Neutralize Poison < 0", s5Rods[0] < 0f);
        check("5 Rods of Curing -> !Healing still > 0", s5Rods[1] > 0f);

        PackState pRPois = makeState(w18, rPoisKit, List.of(
                "10 Rations of Food   8.0 lb",
                "10 Scrolls of Phase Door   5.0 lb",
                "5 Scrolls of Word of Recall   2.5 lb",
                "3 Scrolls of Teleportation   1.5 lb"), 0);
        float[] sRPois = probeScores(eval, "2c. Warrior clvl 18 (wearing Ring of Resist Poison)", pRPois, List.of(
                "a Potion of Neutralize Poison   0.4 lb",
                "a Potion of Cure Critical Wounds   0.4 lb"));
        check("Wearing rPois -> Neutralize Poison < 0", sRPois[0] < 0f);

        // 3. Saturation / Equilibrium Curve (Torches, Food, Phase Door, Phial, Necromancer, Books)
        CharContext low2 = new CharContext(CombatCalc.RACE_ELF, CombatCalc.CLASS_ROGUE,
                2, 0, 2, 24, 0, 300, false, 13f, 14f, 12f, 17f, 13f, true, 22f);
        PackState pEmpty2 = makeState(low2, torchKit, List.of(), 0);
        float[] sEmpty2 = probeScores(eval, "3a. Low-lvl Rogue clvl 2 STR 13 (0 food, 0 torches, wielding Torch)", pEmpty2, List.of(
                "a Ration of Food   0.8 lb",
                "a Wooden Torch (4500 turns)   2.2 lb"));
        check("0 food -> +1 Ration > 0", sEmpty2[0] > 0f);
        check("0 torches -> +1 Torch > 0", sEmpty2[1] > 0f);

        PackState pNeedPhase = makeState(low2, torchKit, List.of(
                "7 Rations of Food   5.6 lb",
                "6 Wooden Torches (4500 turns)   13.2 lb"), 0);
        float[] sNeedPhase = probeScores(eval, "3b. Same clvl 2 STR 13 (holding 7 Rations + 6 Torches, 0 Phase Door)", pNeedPhase, List.of(
                "a Ration of Food   0.8 lb",
                "a Wooden Torch (4500 turns)   2.2 lb",
                "a Scroll of Phase Door   0.5 lb"));
        check("7 Rations -> +1 Ration < 0", sNeedPhase[0] < 0f);
        check("6 Torches -> +1 Torch < 0", sNeedPhase[1] < 0f);
        check("0 Phase Door (after food/torches) -> +1 Phase Door > 0", sNeedPhase[2] > 0f);

        PackState pSatPhase = makeState(low2, torchKit, List.of(
                "7 Rations of Food   5.6 lb",
                "6 Wooden Torches (4500 turns)   13.2 lb",
                "8 Scrolls of Phase Door   4.0 lb"), 0);
        float[] sSatPhase = probeScores(eval, "3c. Same clvl 2 STR 13 (holding 7 Rations + 6 Torches + 8 Phase Doors)", pSatPhase, List.of(
                "a Scroll of Phase Door   0.5 lb"));
        check("8 Phase Doors -> +1 Phase Door < 0", sSatPhase[0] < 0f);

        PackState pPhial = makeState(w18, phialKit, List.of("10 Rations of Food   8.0 lb"), 0);
        float[] sPhial = probeScores(eval, "3d. Wearing Phial of Galadriel (NO_FUEL, 0 torches/oil)", pPhial, List.of(
                "a Wooden Torch (4500 turns)   2.2 lb",
                "a Flask of oil   2.0 lb"));
        check("Phial -> +1 Torch < 0", sPhial[0] < 0f);
        check("Phial -> +1 Oil < 0", sPhial[1] < 0f);

        CharContext necro = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_NECROMANCER,
                5, 3, 3, 40, 25, 400, true, 12f, 18f, 12f, 14f, 12f, true, 25f);
        PackState pNecro = makeState(necro, baseKit(gc, null, null, null), List.of(
                "7 Rations of Food   5.6 lb",
                "a Necromantic Tome [Into the Shadows]   3.0 lb"), 0);
        float[] sNecro = probeScores(eval, "3e. Necromancer clvl 5 (0 torches/oil)", pNecro, List.of(
                "a Wooden Torch (4500 turns)   2.2 lb",
                "a Flask of oil   2.0 lb"));
        check("Necromancer -> +1 Torch < 0", sNecro[0] < 0f);
        check("Necromancer -> +1 Oil < 0", sNecro[1] < 0f);

        CharContext mage5 = new CharContext(CombatCalc.RACE_ELF, CombatCalc.CLASS_MAGE,
                5, 0, 5, 45, 30, 500, true, 11f, 18f, 12f, 15f, 12f, true, 30f);
        PackState pMage0 = makeState(mage5, torchKit, List.of(
                "7 Rations of Food   5.6 lb",
                "6 Wooden Torches (4500 turns)   13.2 lb"), 0);
        float[] sMage0 = probeScores(eval, "3f. Mage clvl 5 (0 copies of [First Spells])", pMage0, List.of(
                "a Book of Magic Spells [First Spells]   3.0 lb",
                "a Holy Book of Prayers [Novice's Handbook]   3.0 lb"));
        check("Mage 0 copies -> [First Spells] > 0", sMage0[0] > 0f);
        check("Mage wrong-class -> [Novice's Handbook] < 0", sMage0[1] < 0f);

        PackState pMage1 = makeState(mage5, torchKit, List.of(
                "7 Rations of Food   5.6 lb",
                "6 Wooden Torches (4500 turns)   13.2 lb",
                "a Book of Magic Spells [First Spells]   3.0 lb"), 0);
        float[] sMage1 = probeScores(eval, "3g. Mage clvl 5 (holding 1 copy of [First Spells])", pMage1, List.of(
                "a Book of Magic Spells [First Spells]   3.0 lb",
                "a Holy Book of Prayers [Novice's Handbook]   3.0 lb"));
        check("Mage 1 copy -> +1 [First Spells] < 0", sMage1[0] < 0f);
        check("Mage wrong-class -> [Novice's Handbook] < 0", sMage1[1] < 0f);

        // 4. Harmful Items & Mismatched Ammo
        float[] sHarm = probeScores(eval, "4a. Known harmful potions (Warrior clvl 3)", pEarly, List.of(
                "a Potion of Poison   0.4 lb",
                "a Potion of Blindness   0.4 lb",
                "a Potion of Salt Water   0.4 lb"));
        check("Harmful Poison < 0", sHarm[0] < 0f);
        check("Harmful Blindness < 0", sHarm[1] < 0f);
        check("Harmful Salt Water < 0", sHarm[2] < 0f);

        CharContext ranger10 = new CharContext(CombatCalc.RACE_ELF, CombatCalc.CLASS_RANGER,
                10, 8, 8, 100, 20, 1000, true, 16f, 13f, 15f, 18f, 14f, true, 40f);
        PackState pRanger = makeState(ranger10, bowKit, List.of(
                "10 Rations of Food   8.0 lb",
                "10 Wooden Torches (4500 turns)   22.0 lb",
                "8 Scrolls of Phase Door   4.0 lb"), 0);
        float[] sAmmo = probeScores(eval, "4b. Elf Ranger clvl 10 wielding Short Bow (0 arrows)", pRanger, List.of(
                "20 Arrows (1d4) (+0,+0)   4.0 lb",
                "20 Bolts (1d5) (+0,+0)   6.0 lb",
                "20 Iron Shots (1d4) (+0,+0)   10.0 lb"));
        check("Ranger Short Bow -> Arrows > 0", sAmmo[0] > 0f);
        check("Ranger Short Bow -> Bolts < 0", sAmmo[1] < 0f);
        check("Ranger Short Bow -> Arrows >> Bolts", sAmmo[0] > sAmmo[1] + 5.0f);
    }

    private static GearItem[] baseKit(GearCatalog gc, String light, String rightRing, String bow) {
        GearItem[] eq = new GearItem[GearProps.NUM_EQUIP];
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) eq[i] = GearItem.empty(GearProps.EQUIP_TO_SLOT[i]);
        eq[GearProps.EQ_WEAPON] = gc.parse("a Long Sword (2d5) (+3,+3)   13.0 lb");
        eq[GearProps.EQ_BODY] = gc.parse("Studded Leather Armour (-1) [12,+2]   10.0 lb");
        if (light != null) eq[GearProps.EQ_LIGHT] = gc.parse(light);
        if (rightRing != null) eq[GearProps.EQ_RIGHT] = gc.parse(rightRing);
        if (bow != null) eq[GearProps.EQ_BOW] = gc.parse(bow);
        return eq;
    }

    private static PackState makeState(CharContext ctx, GearItem[] eq, List<String> packDescs, long spellCapMask) {
        InvenCatalog ic = InvenCatalog.get();
        List<InvenItem> items = new ArrayList<>(packDescs.size());
        for (String d : packDescs) {
            InvenItem it = ic.parse(d);
            if (it.present) items.add(it);
        }
        EquipSummary eqSum = InvenCatalog.summarizeEquip(eq, ctx);
        return new PackState(ctx, eqSum, items, 0, 0, 0, 0, spellCapMask, 0);
    }

    private static float[] probeScores(InvenEvaluator eval, String title, PackState state, List<String> candDescs) {
        InvenCatalog ic = InvenCatalog.get();
        List<InvenItem> cands = new ArrayList<>(candDescs.size());
        for (String d : candDescs) {
            cands.add(d.equals("(nothing)") ? InvenItem.EMPTY : ic.parse(d));
        }
        float[] scores = eval.scoreMarginalAdd(state, cands);
        System.out.println("\n" + title + ":");
        for (int i = 0; i < cands.size(); i++) {
            System.out.printf("  %+6.2f  %s%n", scores[i], candDescs.get(i));
        }
        return scores;
    }

    private static void check(String name, boolean pass) {
        System.out.printf("  [%s] %s%n", pass ? "PASS" : "FAIL", name);
    }

    private static void shuffle(int[] a, Random rng) {
        for (int i = a.length - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int t = a[i]; a[i] = a[j]; a[j] = t;
        }
    }
}
