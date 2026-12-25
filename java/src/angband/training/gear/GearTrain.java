package angband.training.gear;

import angband.training.MpsAutoreleasePool;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearPairExtractor.GearPair;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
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
 * Trains {@link GearScorer} with weighted pairwise Bradley-Terry loss on extracted
 * {@code .gpair.gz} datasets ({@link GearPairExtractor}), evaluates per-source, per-slot and
 * same-kind accuracy on held-out validation traces, and runs qualitative sanity probes.
 *
 * <p>Usage: GearTrain [options] --data DIR
 */
public final class GearTrain {

    /** Per-source sample weights: direct swaps and gear buys weighted highest. */
    private static final float[] SOURCE_WEIGHTS = {
            3.0f, // wield_swap
            1.0f, // wield_empty
            2.5f, // buy_gear
            0.3f, // drop_gear
            0.4f, // sell_gear
            1.0f  // light_swap
    };

    private static void usage() {
        System.err.println("""
                usage: GearTrain [options]
                  --data DIR         directory containing train.gpair.gz and val.gpair.gz (default runs/gear-data)
                  --out DIR          output directory (default runs/gear-<timestamp>)
                  --device mps|cpu   (default mps)
                  --epochs N         training epochs (default 20)
                  --batch B          minibatch size (default 512)
                  --lr X             initial Adam learning rate (default 1e-3)
                  --seed S           (default 1)
                """);
        System.exit(2);
    }

    private record ParsedPair(int source, int eqSlot, float weight, boolean sameKind,
            GearItem winner, GearItem loser, GearItem[] other, CharContext ctx) {}

    public static void main(String[] args) throws Exception {
        Path dataDir = Path.of("runs/gear-data");
        Path out = null;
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
                case "-h", "--help" -> usage();
                default -> usage();
            }
        }
        if (out == null) {
            out = Path.of("runs", "gear-" + LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss")));
        }
        Files.createDirectories(out);
        Files.writeString(out.resolve("run.txt"), "args: " + String.join(" ", args) + "\n");

        System.out.println("loading pairs from " + dataDir + "...");
        List<ParsedPair> train = parseAll(GearPairExtractor.readPairs(dataDir.resolve("train.gpair.gz")));
        List<ParsedPair> val = parseAll(GearPairExtractor.readPairs(dataDir.resolve("val.gpair.gz")));
        System.out.printf("loaded %,d train pairs, %,d val pairs%n", train.size(), val.size());

        Device dev = "mps".equals(device) ? Device.of("mps", 0) : Device.fromName(device);
        long totalSteps = (long) epochs * ((train.size() + batch - 1) / batch);
        Tracker lrTracker = Tracker.cosine()
                .setBaseValue(lr)
                .optFinalValue(lr * 0.05f)
                .setMaxUpdates((int) Math.max(1, totalSteps))
                .build();

        try (Model model = Model.newInstance("gear", dev)) {
            GearScorer scorer = new GearScorer();
            model.setBlock(scorer);
            DefaultTrainingConfig cfg = new DefaultTrainingConfig(Loss.l2Loss())
                    .optDevices(new Device[] {dev})
                    .optOptimizer(Optimizer.adam().optLearningRateTracker(lrTracker).optClipGrad(1.0f).build());

            try (Trainer trainer = model.newTrainer(cfg);
                 PrintWriter csv = new PrintWriter(Files.newBufferedWriter(out.resolve("metrics.csv")))) {
                trainer.initialize(
                        new Shape(1, GearFeatureEncoder.ITEM_DIM),
                        new Shape(1, 3),
                        new Shape(1, GearFeatureEncoder.INTERACT_DIM),
                        new Shape(1, GearFeatureEncoder.NUM_OTHER, GearFeatureEncoder.ITEM_DIM),
                        new Shape(1, GearFeatureEncoder.NUM_OTHER, 3),
                        new Shape(1, GearFeatureEncoder.KIT_AGG_DIM),
                        new Shape(1, GearFeatureEncoder.CHAR_DIM),
                        new Shape(1),
                        new Shape(1));

                long params = 0;
                for (Pair<String, Parameter> p : scorer.getParameters()) params += p.getValue().getArray().size();
                System.out.printf("GearScorer: %,d parameters on %s, %d epochs, batch %d, lr %.1e%n",
                        params, dev, epochs, batch, lr);

                csv.println("epoch,train_loss,train_acc,val_loss,val_acc,val_wield_swap,val_buy_gear,val_same_kind,seconds");
                ParameterStore ps = new ParameterStore(trainer.getManager(), false);
                Random rng = new Random(seed);
                int[] perm = new int[train.size()];
                for (int i = 0; i < perm.length; i++) perm[i] = i;

                double bestSwapAcc = -1.0;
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
                            NDArray ctx = scorer.encodeContext(ps, bd.otherFeats, bd.otherIds, bd.kitAgg,
                                    bd.charFeats, bd.race, bd.cls, true);
                            NDArray sw = scorer.scoreCandidates(ps, bd.winFeats, bd.winIds, bd.winInteract, ctx, true);
                            NDArray sl = scorer.scoreCandidates(ps, bd.loseFeats, bd.loseIds, bd.loseInteract, ctx, true);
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
                    double swapAcc = ev.srcAcc(GearPairExtractor.SRC_WIELD_SWAP);
                    double buyAcc = ev.srcAcc(GearPairExtractor.SRC_BUY_GEAR);
                    double sameKindAcc = ev.sameKindAcc();
                    System.out.printf("ep %2d/%d  tr_loss %.4f acc %.2f%% | val_loss %.4f acc %.2f%%  wield_swap %.2f%%  buy_gear %.2f%%  same_kind %.2f%%  (%.1fs)%n",
                            ep, epochs, trLoss, trAcc, ev.loss, ev.acc(), swapAcc, buyAcc, sameKindAcc, sec);
                    csv.printf("%d,%.5f,%.3f,%.5f,%.3f,%.3f,%.3f,%.3f,%.1f%n",
                            ep, trLoss, trAcc, ev.loss, ev.acc(), swapAcc, buyAcc, sameKindAcc, sec);
                    csv.flush();

                    if (swapAcc >= bestSwapAcc) {
                        bestSwapAcc = swapAcc;
                        model.setProperty("Epoch", String.valueOf(ep));
                        model.save(out, "gear");
                    }
                    if (ep == epochs) {
                        System.out.println("\n=== Validation breakdown (final epoch) ===");
                        ev.printReport();
                    }
                }
            }

            // Run qualitative sanity probe using the best saved checkpoint
            System.out.println("\n=== Qualitative Probe (best checkpoint) ===");
            try (GearEvaluator eval = GearEvaluator.load(out, dev)) {
                runSanityProbe(eval);
            }
        }
    }

    private static List<ParsedPair> parseAll(List<GearPair> raw) {
        GearCatalog gc = GearCatalog.get();
        List<ParsedPair> out = new ArrayList<>(raw.size());
        for (GearPair p : raw) {
            int slot = p.slot();
            GearItem w = p.winner().isEmpty() ? GearItem.empty(slot) : gc.parse(p.winner());
            GearItem l = p.loser().isEmpty() ? GearItem.empty(slot) : gc.parse(p.loser());
            if (w == null || l == null) continue;
            GearItem[] other = new GearItem[GearFeatureEncoder.NUM_OTHER];
            int j = 0;
            for (int eqIdx = 0; eqIdx < GearProps.NUM_EQUIP; eqIdx++) {
                if (eqIdx == p.eqSlot()) continue;
                int s = GearProps.EQUIP_TO_SLOT[eqIdx];
                String str = p.otherEquip()[j];
                GearItem g = str.isEmpty() ? GearItem.empty(s) : gc.parse(str);
                other[j++] = g != null ? g : GearItem.empty(s);
            }
            boolean sameKind = w.present && l.present && w.kindId > 0 && w.kindId == l.kindId;
            float weight = p.source() >= 0 && p.source() < SOURCE_WEIGHTS.length ? SOURCE_WEIGHTS[p.source()] : 1.0f;
            out.add(new ParsedPair(p.source(), p.eqSlot(), weight, sameKind, w, l, other, p.ctx()));
        }
        return out;
    }

    private record BatchData(NDArray winFeats, NDArray winIds, NDArray winInteract,
            NDArray loseFeats, NDArray loseIds, NDArray loseInteract,
            NDArray otherFeats, NDArray otherIds, NDArray kitAgg, NDArray charFeats,
            NDArray race, NDArray cls, NDArray weights) {}

    private static BatchData buildBatch(List<ParsedPair> data, int[] perm, int off, int n, NDManager m) {
        int ID = GearFeatureEncoder.ITEM_DIM, IND = GearFeatureEncoder.INTERACT_DIM;
        int KD = GearFeatureEncoder.KIT_AGG_DIM, CD = GearFeatureEncoder.CHAR_DIM;
        int K = GearFeatureEncoder.NUM_OTHER;

        float[] winF = new float[n * ID], loseF = new float[n * ID];
        long[] winId = new long[n * 3], loseId = new long[n * 3];
        float[] winInt = new float[n * IND], loseInt = new float[n * IND];
        float[] othF = new float[n * K * ID];
        long[] othId = new long[n * K * 3];
        float[] kitA = new float[n * KD];
        float[] charF = new float[n * CD];
        long[] race = new long[n], cls = new long[n];
        float[] weights = new float[n];
        GearFeatureEncoder.KitState kitState = new GearFeatureEncoder.KitState();

        for (int i = 0; i < n; i++) {
            ParsedPair p = data.get(perm != null ? perm[off + i] : off + i);
            boolean wornIsWinner = p.source == GearPairExtractor.SRC_DROP_GEAR
                    || p.source == GearPairExtractor.SRC_SELL_GEAR;
            GearItem worn = wornIsWinner ? p.winner : p.loser;
            // For in-pack pairs, both items are already inside ctx.burdenLb(); for store buys, only worn is.
            float extraSub = p.source == GearPairExtractor.SRC_BUY_GEAR
                    ? 0f
                    : (wornIsWinner ? (p.loser.present ? p.loser.weightLb : 0f)
                            : (p.winner.present ? p.winner.weightLb : 0f));
            CharContext baseCtx = GearFeatureEncoder.stripWornFromContext(p.ctx, worn, extraSub);
            for (int j = 0; j < K; j++) {
                GearFeatureEncoder.encodeItem(p.other[j], othF, (i * K + j) * ID);
                GearFeatureEncoder.encodeItemIds(p.other[j], othId, (i * K + j) * 3);
            }
            GearFeatureEncoder.encodeKitAgg(p.other, p.eqSlot, baseCtx, kitA, i * KD, kitState);
            GearFeatureEncoder.encodeItem(p.winner, winF, i * ID);
            GearFeatureEncoder.encodeItemIds(p.winner, winId, i * 3);
            GearFeatureEncoder.encodeInteract(p.winner, kitState, winInt, i * IND);
            GearFeatureEncoder.encodeItem(p.loser, loseF, i * ID);
            GearFeatureEncoder.encodeItemIds(p.loser, loseId, i * 3);
            GearFeatureEncoder.encodeInteract(p.loser, kitState, loseInt, i * IND);
            GearFeatureEncoder.encodeChar(baseCtx, GearProps.EQUIP_TO_SLOT[p.eqSlot], charF, i * CD);
            race[i] = GearFeatureEncoder.clampRace(baseCtx.race());
            cls[i] = GearFeatureEncoder.clampClass(baseCtx.cls());
            weights[i] = p.weight;
        }

        return new BatchData(
                m.create(winF, new Shape(n, ID)), m.create(winId, new Shape(n, 3)), m.create(winInt, new Shape(n, IND)),
                m.create(loseF, new Shape(n, ID)), m.create(loseId, new Shape(n, 3)), m.create(loseInt, new Shape(n, IND)),
                m.create(othF, new Shape(n, K, ID)), m.create(othId, new Shape(n, K, 3)),
                m.create(kitA, new Shape(n, KD)), m.create(charF, new Shape(n, CD)),
                m.create(race, new Shape(n)), m.create(cls, new Shape(n)), m.create(weights, new Shape(n)));
    }

    private static final class EvalResult {
        double loss;
        long total, correct;
        long[] srcTot = new long[GearPairExtractor.NUM_SOURCES];
        long[] srcCor = new long[GearPairExtractor.NUM_SOURCES];
        long[] slotTot = new long[GearProps.NUM_SLOTS];
        long[] slotCor = new long[GearProps.NUM_SLOTS];
        long sameKindTot, sameKindCor;

        double acc() { return 100.0 * correct / Math.max(1, total); }
        double srcAcc(int s) { return 100.0 * srcCor[s] / Math.max(1, srcTot[s]); }
        double sameKindAcc() { return 100.0 * sameKindCor / Math.max(1, sameKindTot); }

        void printReport() {
            System.out.printf("Overall: %.2f%% (%,d / %,d), loss %.4f%n", acc(), correct, total, loss);
            System.out.printf("Same-base-kind swaps: %.2f%% (%,d / %,d)%n", sameKindAcc(), sameKindCor, sameKindTot);
            System.out.println("By source:");
            for (int s = 0; s < GearPairExtractor.NUM_SOURCES; s++) {
                if (srcTot[s] > 0) {
                    System.out.printf("  %-12s  %6.2f%%  (%,d / %,d)%n",
                            GearPairExtractor.SOURCE_NAMES[s], srcAcc(s), srcCor[s], srcTot[s]);
                }
            }
            System.out.println("By slot:");
            for (int s = 0; s < GearProps.NUM_SLOTS; s++) {
                if (slotTot[s] > 0) {
                    System.out.printf("  %-8s  %6.2f%%  (%,d / %,d)%n",
                            GearProps.SLOT_NAMES[s], 100.0 * slotCor[s] / slotTot[s], slotCor[s], slotTot[s]);
                }
            }
        }
    }

    private static EvalResult evaluate(List<ParsedPair> val, int batch, GearScorer scorer,
            ParameterStore ps, NDManager root, Device dev) {
        EvalResult ev = new EvalResult();
        double lossSum = 0;
        for (int off = 0; off < val.size(); off += batch) {
            int n = Math.min(batch, val.size() - off);
            try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
                 NDManager sub = root.newSubManager(dev)) {
                BatchData bd = buildBatch(val, null, off, n, sub);
                NDArray ctx = scorer.encodeContext(ps, bd.otherFeats, bd.otherIds, bd.kitAgg,
                        bd.charFeats, bd.race, bd.cls, false);
                NDArray sw = scorer.scoreCandidates(ps, bd.winFeats, bd.winIds, bd.winInteract, ctx, false);
                NDArray sl = scorer.scoreCandidates(ps, bd.loseFeats, bd.loseIds, bd.loseInteract, ctx, false);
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
                    int slot = GearProps.EQUIP_TO_SLOT[p.eqSlot];
                    ev.slotTot[slot]++;
                    if (ok) ev.slotCor[slot]++;
                    if (p.sameKind) {
                        ev.sameKindTot++;
                        if (ok) ev.sameKindCor++;
                    }
                }
            }
        }
        ev.loss = lossSum / Math.max(1, ev.total);
        return ev;
    }

    private static void runSanityProbe(GearEvaluator eval) {
        GearCatalog gc = GearCatalog.get();
        GearItem[] emptyKit = new GearItem[GearProps.NUM_EQUIP];
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) emptyKit[i] = GearItem.empty(GearProps.EQUIP_TO_SLOT[i]);

        CharContext warrior15 = new CharContext(0, 0, 15, 15, 15, 220, 0, 2000, false, 18.5f, 10, 10, 17, 17, true, 60f);
        CharContext mage15 = new CharContext(2, 1, 15, 15, 15, 110, 60, 2000, true, 12, 18.5f, 12, 15, 13, true, 30f);

        List<String> weapons = List.of(
                "a Dagger (1d4) (+0,+0)   1.2 lb",
                "a Dagger (1d4) (+7,+5)   1.2 lb",
                "the Dagger 'Narthanc' (1d4) (+9,+12) [+10]   1.2 lb",
                "a Long Sword (2d5) (+4,+5)   13.0 lb",
                "a Long Sword of Westernesse (2d5) (+8,+9) <+2>   13.0 lb",
                "the Long Sword 'Ringil' (4d5) (+22,+25) <+10, +1>   13.0 lb");
        probeRank(eval, "Warrior L15 weapons", warrior15, emptyKit, GearProps.EQ_WEAPON, weapons);

        List<String> armor = List.of(
                "(nothing)",
                "a Robe [2,+0]   2.0 lb",
                "a Robe of Resist Acid [2,+6]   2.0 lb",
                "Studded Leather Armour (-1) [12,+2]   10.0 lb",
                "Full Plate Armour (-3) [25,+5]   38.0 lb",
                "the Soft Leather Armour 'Hithlomir' [10,+20] <+3>   8.0 lb");
        probeRank(eval, "Warrior L15 body armor", warrior15, emptyKit, GearProps.EQ_BODY, armor);
        probeRank(eval, "Mage L15 body armor", mage15, emptyKit, GearProps.EQ_BODY, armor);

        // Test kit synergy: comparing Ring of Resist Fire vs Ring of Free Action when wearing Resist Fire armor!
        List<String> rings = List.of(
                "(nothing)",
                "a Ring of Protection [+5]   0.2 lb",
                "a Ring of Flames [+8]   0.2 lb",
                "a Ring of Free Action   0.2 lb",
                "a Ring of Speed <+5>   0.2 lb");
        probeRank(eval, "Warrior L15 rings (empty kit)", warrior15, emptyKit, GearProps.EQ_RIGHT, rings);
        GearItem[] fireKit = emptyKit.clone();
        fireKit[GearProps.EQ_BODY] = gc.parse("a Red Dragon Scale Mail (-2) [30,+10]   20.0 lb");
        fireKit[GearProps.EQ_LEFT] = gc.parse("a Ring of Free Action   0.2 lb");
        probeRank(eval, "Warrior L15 rings (already wearing Red DSM + Ring of Free Action)", warrior15, fireKit, GearProps.EQ_RIGHT, rings);

        // P1: Low-STR L1 Dwarf Warrior heavy-weapon blow collapse probe (Dagger 1.2 lb vs Lance 30.0 lb)
        CharContext dwarfW1 = new CharContext(CombatCalc.RACE_DWARF, CombatCalc.CLASS_WARRIOR,
                1, 1, 1, 22, 0, 100, false, 17, 7, 12, 13, 17, true, 25f);
        probeRank(eval, "Dwarf Warrior L1 weapons (STR 17: Dagger vs 30lb Lance)", dwarfW1, emptyKit, GearProps.EQ_WEAPON, List.of(
                "a Dagger (1d4) (+0,+0)   1.2 lb",
                "a Lance (2d8) (+4,+5)   30.0 lb",
                "a Short Sword (1d7) (+2,+2)   8.0 lb"));

        // P3: Gnome (intrinsic FREE_ACT) rings probe
        CharContext gnome12 = new CharContext(CombatCalc.RACE_GNOME, CombatCalc.CLASS_MAGE,
                12, 12, 12, 90, 50, 1500, true, 12, 18.5f, 12, 16, 14, true, 25f);
        probeRank(eval, "Gnome Mage L12 rings (intrinsic FREE_ACT)", gnome12, emptyKit, GearProps.EQ_RIGHT, List.of(
                "a Ring of Protection [+8]   0.2 lb",
                "a Ring of Free Action   0.2 lb"));

        // P1.3: Bow with matching ammo vs no matching ammo
        CharContext archerWithArrows = new CharContext(CombatCalc.RACE_ELF, CombatCalc.CLASS_RANGER,
                12, 12, 12, 140, 30, 1500, true, 16, 14, 15, 18, 14, true, 40f,
                CombatCalc.AMMO_KNOWN | CombatCalc.AMMO_ARROW);
        probeRank(eval, "Elf Ranger L12 bows (has arrows, no bolts/shots)", archerWithArrows, emptyKit, GearProps.EQ_BOW, List.of(
                "a Short Bow (x2) (+4,+4)   3.0 lb",
                "a Light Crossbow (x3) (+5,+5)   11.0 lb",
                "a Sling (x2) (+4,+4)   0.5 lb"));
    }

    private static void probeRank(GearEvaluator eval, String title, CharContext ctx, GearItem[] eq,
            int eqSlot, List<String> rawItems) {
        GearCatalog gc = GearCatalog.get();
        int slot = GearProps.EQUIP_TO_SLOT[eqSlot];
        List<GearItem> items = new ArrayList<>();
        for (String r : rawItems) items.add(r.equals("(nothing)") ? GearItem.empty(slot) : gc.parse(r));
        float[] scores = eval.scoreSlot(ctx, eq, eqSlot, items);
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < items.size(); i++) order.add(i);
        order.sort((a, b) -> Float.compare(scores[b], scores[a]));
        System.out.println("\n" + title + ":");
        for (int idx : order) {
            System.out.printf("  %+6.2f  %s%n", scores[idx], rawItems.get(idx));
        }
    }

    private static void shuffle(int[] a, Random rng) {
        for (int i = a.length - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int t = a[i]; a[i] = a[j]; a[j] = t;
        }
    }
}
