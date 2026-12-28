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

    /** Per-source sample weights: direct swaps, buys, and verified negative takeoffs weighted highest. */
    private static final float[] SOURCE_WEIGHTS = {
            3.0f, // wield_swap
            1.0f, // wield_empty
            2.5f, // buy_gear
            0.3f, // drop_gear
            0.4f, // sell_gear
            1.0f, // light_swap
            1.0f  // takeoff (EMPTY > harmful/encumbering removed_item)
    };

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

    private static void usage() {
        System.err.println("""
                usage: GearTrain [options]
                  --data DIR         directory containing train.gpair.gz and val.gpair.gz (default runs/gear-data-v2)
                  --out DIR          output directory (default runs/gear-<timestamp>)
                  --device mps|cpu   (default mps)
                  --epochs N         training epochs (default 25)
                  --batch B          minibatch size (default 512)
                  --lr X             initial Adam learning rate (default 1e-3)
                  --seed S           (default 1)
                  --probe-only PATH  skip training and run qualitative probe on existing checkpoint
                """);
        System.exit(2);
    }

    private record ParsedPair(int source, int eqSlot, float weight, boolean sameKind, boolean survivalUpgrade,
            GearItem winner, GearItem loser, GearItem[] other, CharContext ctx) {}

    public static void main(String[] args) throws Exception {
        Path dataDir = Path.of("runs/gear-data-v2");
        Path out = null;
        Path probeOnly = null;
        String device = "mps";
        int epochs = 25, batch = 512;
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
            try (GearEvaluator eval = GearEvaluator.load(probeOnly, dev)) {
                runSanityProbe(eval);
            }
            return;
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
                    .optOptimizer(Optimizer.adam().optLearningRateTracker(lrTracker)
                            .optWeightDecays(1e-4f).optClipGrad(1.0f).build());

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

                double bestScore = -1.0;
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
                            NDArray reg = sw.square().add(sl.square()).mean().mul(2e-4f);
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

                    // Balance accuracy on real decisions with calibrated val_loss (prefers converged late epochs)
                    double composite = 0.60 * swapAcc + 0.25 * buyAcc + 0.15 * ev.acc() - 25.0 * ev.loss;
                    if (composite >= bestScore) {
                        bestScore = composite;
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
            boolean survivalUp = isSurvivalUpgrade(w, l, other, p.ctx());
            float weight = computePairWeight(p.source(), p.eqSlot(), w, l, other, p.ctx());
            out.add(new ParsedPair(p.source(), p.eqSlot(), weight, sameKind, survivalUp, w, l, other, p.ctx()));
        }
        return out;
    }

    /**
     * Computes sample weight for a training pair, boosting rare high-signal drop/sell contrasts
     * (heavy-weapon rejection, caster {@code cumber_armor} rejection, and redundant survival
     * ring/amulet rejection) while downweighting noisy temporarily-drained-STR heavy-wield wins.
     */
    private static float computePairWeight(int source, int eqSlot, GearItem w, GearItem l,
            GearItem[] other, CharContext ctx) {
        float weight = source >= 0 && source < SOURCE_WEIGHTS.length ? SOURCE_WEIGHTS[source] : 1.0f;
        boolean isDropOrSell = source == GearPairExtractor.SRC_DROP_GEAR || source == GearPairExtractor.SRC_SELL_GEAR;
        int slot = GearProps.EQUIP_TO_SLOT[eqSlot];

        if ((eqSlot == GearProps.EQ_WEAPON || eqSlot == GearProps.EQ_BOW) && ctx.hasSidebarStats()) {
            GearItem worn = isDropOrSell ? w : l;
            float extraSub = source == GearPairExtractor.SRC_BUY_GEAR ? 0f
                    : (isDropOrSell ? (l.present ? l.weightLb : 0f) : (w.present ? w.weightLb : 0f));
            CharContext base = GearFeatureEncoder.stripWornFromContext(ctx, worn, extraSub);
            float baseStr = CombatCalc.baseStat(base, CombatCalc.STAT_STR);
            int wStr = CombatCalc.statIndex(baseStr + (w.present ? w.mods[CombatCalc.STAT_STR] : 0f));
            int lStr = CombatCalc.statIndex(baseStr + (l.present ? l.mods[CombatCalc.STAT_STR] : 0f));
            boolean wHeavy = w.present && (eqSlot == GearProps.EQ_WEAPON
                    ? CombatCalc.isHeavyWield(wStr, w.weightLb)
                    : CombatCalc.isHeavyShoot(wStr, w.weightLb));
            boolean lHeavy = l.present && (eqSlot == GearProps.EQ_WEAPON
                    ? CombatCalc.isHeavyWield(lStr, l.weightLb)
                    : CombatCalc.isHeavyShoot(lStr, l.weightLb));
            if (!wHeavy && lHeavy && isDropOrSell) {
                return Math.max(weight, 5.0f);
            }
            if (wHeavy && !lHeavy) {
                return 0.1f; // noisy temporarily-drained-STR artifact hold
            }
        }

        if (isDropOrSell && CombatCalc.isCaster(ctx.cls()) && CombatCalc.isArmorSlot(slot)) {
            int otherArmor = 0;
            for (GearItem g : other) {
                if (g != null && g.present && CombatCalc.isArmorSlot(g.slot)) {
                    otherArmor += Math.max(0, Math.round(g.weightLb * 10f));
                }
            }
            boolean wCumber = CombatCalc.isCumberArmor(ctx.cls(),
                    otherArmor + (w.present ? Math.max(0, Math.round(w.weightLb * 10f)) : 0));
            boolean lCumber = CombatCalc.isCumberArmor(ctx.cls(),
                    otherArmor + (l.present ? Math.max(0, Math.round(l.weightLb * 10f)) : 0));
            if (!wCumber && lCumber) {
                return Math.max(weight, 1.5f);
            }
        }

        if (isDropOrSell && (slot == GearProps.SLOT_RING || slot == GearProps.SLOT_AMULET) && l.present) {
            long kitFlags = CombatCalc.intrinsicFlagMask(ctx.race(), ctx.cls(), ctx.clvl());
            long kitRes = CombatCalc.intrinsicResMask(ctx.race(), ctx.cls());
            for (GearItem g : other) {
                if (g == null || !g.present) continue;
                kitFlags |= g.flags;
                for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) if (g.resists[e] >= 1) kitRes |= 1L << e;
            }
            boolean dupPois = l.resists[GearProps.elemIndex("POIS")] >= 1 && (kitRes & RES_POIS_MASK) != 0L;
            boolean dupFlag = (l.flags & CRITICAL_SURVIVAL_FLAGS & kitFlags) != 0L;
            if (dupPois || dupFlag) {
                return Math.max(weight, 1.3f);
            }
        }
        return weight;
    }

    private static boolean isSurvivalUpgrade(GearItem w, GearItem l, GearItem[] other, CharContext ctx) {
        if (!w.present) return false;
        long covFlags = CombatCalc.intrinsicFlagMask(ctx.race(), ctx.cls(), ctx.clvl());
        long covRes = CombatCalc.intrinsicResMask(ctx.race(), ctx.cls());
        for (GearItem g : other) {
            if (g == null || !g.present) continue;
            covFlags |= g.flags;
            for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) if (g.resists[e] >= 1) covRes |= 1L << e;
        }
        if (l.present) {
            covFlags |= l.flags;
            for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) if (l.resists[e] >= 1) covRes |= 1L << e;
        }
        if ((w.flags & CRITICAL_SURVIVAL_FLAGS & ~covFlags) != 0L) return true;
        long wRes = 0L;
        for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) if (w.resists[e] >= 1) wRes |= 1L << e;
        long wanted = RES_POIS_MASK | (Math.max(ctx.depth(), ctx.maxDepth()) >= 10 ? BASE4_RES_MASK : 0L);
        return (wRes & wanted & ~covRes) != 0L;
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
        List<Float> swapDiffsAll = new ArrayList<>();
        List<Float> swapDiffsSurvival = new ArrayList<>();
        List<Float> swapDiffsNumeric = new ArrayList<>();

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
            System.out.println("Score calibration (val wield_swap sw - sl quantiles):");
            printQuantiles("  all swaps      ", swapDiffsAll);
            printQuantiles("  survival-lock  ", swapDiffsSurvival);
            printQuantiles("  numeric/other  ", swapDiffsNumeric);
        }

        private static void printQuantiles(String label, List<Float> vals) {
            if (vals.isEmpty()) return;
            vals.sort(Float::compare);
            int n = vals.size();
            float p10 = vals.get(Math.min(n - 1, (int) (0.10 * n)));
            float p25 = vals.get(Math.min(n - 1, (int) (0.25 * n)));
            float p50 = vals.get(Math.min(n - 1, (int) (0.50 * n)));
            float p75 = vals.get(Math.min(n - 1, (int) (0.75 * n)));
            float p90 = vals.get(Math.min(n - 1, (int) (0.90 * n)));
            long pos = vals.stream().filter(v -> v > 0f).count();
            System.out.printf("%s n=%,5d acc=%5.2f%%  p10=%+5.2f  p25=%+5.2f  p50=%+5.2f  p75=%+5.2f  p90=%+5.2f%n",
                    label, n, 100.0 * pos / n, p10, p25, p50, p75, p90);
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
                    if (p.source == GearPairExtractor.SRC_WIELD_SWAP) {
                        ev.swapDiffsAll.add(diffs[i]);
                        if (p.survivalUpgrade) ev.swapDiffsSurvival.add(diffs[i]);
                        else ev.swapDiffsNumeric.add(diffs[i]);
                    }
                }
            }
        }
        ev.loss = lossSum / Math.max(1, ev.total);
        return ev;
    }

    private static int probePassed, probeTotal;

    private static void checkProbe(String label, boolean ok) {
        probeTotal++;
        if (ok) probePassed++;
        System.out.printf("  [%s] %s%n", ok ? "PASS" : "FAIL", label);
    }

    private static void runSanityProbe(GearEvaluator eval) {
        probePassed = 0;
        probeTotal = 0;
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
        float[] w15 = probeRank(eval, "Warrior L15 weapons", warrior15, emptyKit, GearProps.EQ_WEAPON, weapons);
        checkProbe("Ringil > Westernesse > +7,+5 Dagger > +0,+0 Dagger",
                w15[5] > w15[4] && w15[4] > w15[1] && w15[1] > w15[0]);

        List<String> armor = List.of(
                "(nothing)",
                "a Robe [2,+0]   2.0 lb",
                "a Robe of Resist Acid [2,+6]   2.0 lb",
                "Studded Leather Armour (-1) [12,+2]   10.0 lb",
                "Full Plate Armour (-3) [25,+5]   38.0 lb",
                "the Soft Leather Armour 'Hithlomir' [10,+20] <+3>   8.0 lb");
        float[] wa15 = probeRank(eval, "Warrior L15 body armor", warrior15, emptyKit, GearProps.EQ_BODY, armor);
        checkProbe("Warrior L15: Hithlomir > Full Plate > Studded Leather > Robe > (nothing)",
                wa15[5] > wa15[4] && wa15[4] > wa15[3] && wa15[3] > wa15[1] && wa15[1] > wa15[0]);

        float[] ma15 = probeRank(eval, "Mage L15 body armor (cumber_armor at >30lb)", mage15, emptyKit, GearProps.EQ_BODY, armor);
        checkProbe("Mage L15: Hithlomir > Studded Leather > Full Plate 38lb",
                ma15[5] > ma15[3] && ma15[3] > ma15[4]);
        checkProbe("Mage L15: Robe of Resist Acid > Full Plate 38lb", ma15[2] > ma15[4]);

        // Mage L15 gloves (Angband 4.2.5: no PF_CUMBER_GLOVE; cumber_armor applies when total armor weight > 30 lb)
        List<String> gloves = List.of(
                "(nothing)",
                "a Set of Leather Gloves [1,+3]   1.0 lb",
                "a Set of Leather Gloves of Free Action [1,+3]   1.0 lb",
                "a Set of Caestus [5,+3]   4.0 lb");
        float[] mgFree = probeRank(eval, "Mage L15 gloves (unencumbered, 0 lb other armor)", mage15, emptyKit, GearProps.EQ_HANDS, gloves);
        checkProbe("Mage L15 unencumbered: Gloves of FA > plain Gloves > (nothing)",
                mgFree[2] > mgFree[1] && mgFree[1] > mgFree[0]);

        GearItem[] mageNearCap = emptyKit.clone();
        mageNearCap[GearProps.EQ_BODY] = gc.parse("Chain Mail (-2) [16,+4]   22.0 lb");
        mageNearCap[GearProps.EQ_HEAD] = gc.parse("an Iron Helm [5,+2]   7.5 lb"); // 29.5 lb total (cap 30.0 lb)
        float[] mgCap = probeRank(eval, "Mage L15 gloves (29.5 lb armor: 4lb Caestus triggers cumber_armor)", mage15, mageNearCap, GearProps.EQ_HANDS, gloves);
        checkProbe("Mage L15 at 29.5lb armor: Gloves of FA (1.0lb) > Caestus (4.0lb encumbering)",
                mgCap[2] > mgCap[3]);

        float[] wg15 = probeRank(eval, "Warrior L15 gloves", warrior15, emptyKit, GearProps.EQ_HANDS, gloves);
        checkProbe("Warrior L15: Gloves of FA > plain Gloves > (nothing) and Caestus > (nothing)",
                wg15[2] > wg15[1] && wg15[1] > wg15[0] && wg15[3] > wg15[0]);

        // Test kit synergy: comparing Ring of Resist Fire vs Ring of Free Action when wearing Resist Fire armor!
        List<String> rings = List.of(
                "(nothing)",
                "a Ring of Protection [+5]   0.2 lb",
                "a Ring of Flames [+8]   0.2 lb",
                "a Ring of Free Action   0.2 lb",
                "a Ring of Speed <+5>   0.2 lb");
        float[] rEmpty = probeRank(eval, "Warrior L15 rings (empty kit)", warrior15, emptyKit, GearProps.EQ_RIGHT, rings);
        checkProbe("Warrior L15 empty kit: Free Action > Protection [+5]", rEmpty[3] > rEmpty[1]);

        GearItem[] fireKit = emptyKit.clone();
        fireKit[GearProps.EQ_BODY] = gc.parse("a Red Dragon Scale Mail (-2) [30,+10]   20.0 lb");
        fireKit[GearProps.EQ_LEFT] = gc.parse("a Ring of Free Action   0.2 lb");
        float[] rCov = probeRank(eval, "Warrior L15 rings (already wearing Red DSM + Ring of Free Action)", warrior15, fireKit, GearProps.EQ_RIGHT, rings);
        checkProbe("Warrior L15 with FA+rFire: Speed <+5> > Protection [+5] > duplicate FA",
                rCov[4] > rCov[1] && rCov[1] > rCov[3]);

        // P1: Low-STR L1 Dwarf Warrior heavy-weapon blow collapse probe (Dagger 1.2 lb vs Lance 30.0 lb)
        CharContext dwarfW1 = new CharContext(CombatCalc.RACE_DWARF, CombatCalc.CLASS_WARRIOR,
                1, 1, 1, 22, 0, 100, false, 17, 7, 12, 13, 17, true, 25f);
        float[] dw1 = probeRank(eval, "Dwarf Warrior L1 weapons (STR 17: Dagger vs 30lb Lance)", dwarfW1, emptyKit, GearProps.EQ_WEAPON, List.of(
                "a Dagger (1d4) (+0,+0)   1.2 lb",
                "a Lance (2d8) (+4,+5)   30.0 lb",
                "a Short Sword (1d7) (+2,+2)   8.0 lb"));
        checkProbe("Dwarf Warrior L1 STR 17: Short Sword > Dagger > 30lb heavy Lance",
                dw1[2] > dw1[0] && dw1[0] > dw1[1]);

        // P3: Gnome (intrinsic FREE_ACT) rings probe
        CharContext gnome12 = new CharContext(CombatCalc.RACE_GNOME, CombatCalc.CLASS_MAGE,
                12, 12, 12, 90, 50, 1500, true, 12, 18.5f, 12, 16, 14, true, 25f);
        float[] gn12 = probeRank(eval, "Gnome Mage L12 rings (intrinsic FREE_ACT)", gnome12, emptyKit, GearProps.EQ_RIGHT, List.of(
                "a Ring of Protection [+8]   0.2 lb",
                "a Ring of Free Action   0.2 lb"));
        checkProbe("Gnome Mage L12 (intrinsic FA): Ring of Protection [+8] > Ring of Free Action",
                gn12[0] > gn12[1]);

        // P1.3: Bow with matching ammo vs no matching ammo
        CharContext archerWithArrows = new CharContext(CombatCalc.RACE_ELF, CombatCalc.CLASS_RANGER,
                12, 12, 12, 140, 30, 1500, true, 16, 14, 15, 18, 14, true, 40f,
                CombatCalc.AMMO_KNOWN | CombatCalc.AMMO_ARROW);
        float[] bow12 = probeRank(eval, "Elf Ranger L12 bows (has arrows, no bolts/shots)", archerWithArrows, emptyKit, GearProps.EQ_BOW, List.of(
                "a Short Bow (x2) (+4,+4)   3.0 lb",
                "a Light Crossbow (x3) (+5,+5)   11.0 lb",
                "a Sling (x2) (+4,+4)   0.5 lb"));
        checkProbe("Elf Ranger L12 (arrows only): Short Bow > Light Crossbow", bow12[0] > bow12[1]);
        checkProbe("Elf Ranger L12 (arrows only): Short Bow > Sling", bow12[0] > bow12[2]);

        // Warrior L38 missing rPois vs covered rPois
        CharContext warrior38 = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                38, 38, 38, 700, 0, 50000, false, 30f, 14f, 14f, 26f, 28f, true, 110f);
        GearItem[] noPoisKit = emptyKit.clone();
        noPoisKit[GearProps.EQ_BODY] = gc.parse("a Red Dragon Scale Mail (-2) [30,+10]   20.0 lb");
        noPoisKit[GearProps.EQ_LEFT] = gc.parse("a Ring of Free Action   0.2 lb");
        List<String> poisRings = List.of(
                "a Ring of Resist Poison   0.2 lb",
                "a Ring of Protection [+6]   0.2 lb");
        float[] pMiss = probeRank(eval, "Warrior L38 rings (missing rPois)", warrior38, noPoisKit, GearProps.EQ_RIGHT, poisRings);
        checkProbe("Warrior L38 missing rPois: Ring of Resist Poison > Ring of Protection [+6]",
                pMiss[0] > pMiss[1]);

        GearItem[] hasPoisKit = noPoisKit.clone();
        hasPoisKit[GearProps.EQ_BODY] = gc.parse("a Green Dragon Scale Mail (-2) [30,+10]   20.0 lb");
        float[] pCov = probeRank(eval, "Warrior L38 rings (already wearing Green DSM with rPois)", warrior38, hasPoisKit, GearProps.EQ_RIGHT, poisRings);
        checkProbe("Warrior L38 covered rPois: Ring of Protection [+6] > duplicate Ring of Resist Poison",
                pCov[1] > pCov[0]);

        System.out.printf("%nQualitative Probe Summary: %d / %d PASSED%n", probePassed, probeTotal);
    }

    private static float[] probeRank(GearEvaluator eval, String title, CharContext ctx, GearItem[] eq,
            int eqSlot, List<String> rawItems) {
        GearCatalog gc = GearCatalog.get();
        int slot = GearProps.EQUIP_TO_SLOT[eqSlot];
        List<GearItem> items = new ArrayList<>();
        for (String r : rawItems) {
            GearItem g = r.equals("(nothing)") ? GearItem.empty(slot) : gc.parse(r);
            if (g == null) throw new IllegalArgumentException("failed to parse probe item: " + r);
            items.add(g);
        }
        float[] scores = eval.scoreSlot(ctx, eq, eqSlot, items);
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < items.size(); i++) order.add(i);
        order.sort((a, b) -> Float.compare(scores[b], scores[a]));
        System.out.println("\n" + title + ":");
        for (int idx : order) {
            System.out.printf("  %+6.2f  %s%n", scores[idx], rawItems.get(idx));
        }
        return scores;
    }

    private static void shuffle(int[] a, Random rng) {
        for (int i = a.length - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int t = a[i]; a[i] = a[j]; a[j] = t;
        }
    }
}
